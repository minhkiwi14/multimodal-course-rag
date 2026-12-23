"""Run held-out questions without loading reference answers or relevance labels."""

import argparse
import json
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient

from ask_materials import CACHE, COLLECTION, INDEX, MODEL, check_index, identifier_abstention
from experiment_big_o import generate_trial, installed_models
from index_chunks import ROOT, sha256_file, write_json
from grounding_checks import safe_answer
from progress import Progress
from retrieval_strategy import search
from paths import resolve_code_file

QUESTIONS = ROOT / "evaluation" / "heldout_v1" / "questions.json"
AUDIT = ROOT / "evaluation" / "heldout_v1" / "audit.json"
RUNS = ROOT / "experiments" / "heldout_v1"


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("course", "unfiltered"), default="course")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--retrieve-only", action="store_true")
    args = parser.parse_args()
    dataset = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    questions = dataset["questions"]
    if not questions or len({item["id"] for item in questions}) != len(questions):
        raise ValueError("Questions must have unique IDs")
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    if audit["questions_sha256"] != sha256_file(QUESTIONS) or audit["index_manifest_sha256"] != sha256_file(INDEX / "manifest.json"):
        raise ValueError("Held-out audit does not match the questions or index; revalidate before running")
    with Progress("held-out evaluation") as progress:
        progress.update("Loading query model and checking index")
        embedding = TextEmbedding(model_name=MODEL, cache_dir=str(CACHE), threads=4, local_files_only=True)
        checkpoint = check_index(INDEX, embedding)
        installed = installed_models() if not args.retrieve_only else {}
        if not args.retrieve_only and args.model not in installed:
            raise RuntimeError(f"Local model not installed: {args.model}")
        folder = RUNS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        folder.mkdir(parents=True, exist_ok=False)
        path = folder / "results.json"
        result = {"dataset_id": dataset["id"], "questions_sha256": sha256_file(QUESTIONS),
                  "sealed_key_sha256": audit["key_sha256"], "audit_sha256": sha256_file(AUDIT),
                  "index_manifest_sha256": sha256_file(INDEX / "manifest.json"),
                  "runner_sha256": sha256_file(Path(__file__)), "query_code_sha256": sha256_file(resolve_code_file("ask_materials.py")),
                  "retrieval_code_sha256": sha256_file(resolve_code_file("retrieval_strategy.py")),
                  "grounding_code_sha256": sha256_file(resolve_code_file("grounding_checks.py")),
                  "generation_code_sha256": sha256_file(resolve_code_file("experiment_big_o.py")),
                  "mode": args.mode, "top_k": 5, "model": None if args.retrieve_only else args.model,
                  "model_digest": installed.get(args.model), "generation_settings": {"temperature": 0, "num_ctx": 4096, "num_predict": 512, "num_gpu": 0},
                  "status": "running", "cases": []}
        write_json(path, result)
        try:
            with closing(QdrantClient(path=str(INDEX / "qdrant"))) as client:
                if client.count(COLLECTION, exact=True).count != checkpoint["processed"]:
                    raise RuntimeError("Index count does not match its checkpoint")
                for i, question in enumerate(questions, 1):
                    progress.update(f"Retrieving {i}/{len(questions)}: {question['id']}")
                    started = time.perf_counter()
                    hits = search(client, embedding, question["question"], question["course"] if args.mode == "course" else None, 5)
                    result["cases"].append({"question": question, "hits": hits, "retrieval_seconds": round(time.perf_counter() - started, 3)})
                    write_json(path, result)
            if not args.retrieve_only:
                for i, record in enumerate(result["cases"], 1):
                    progress.update(f"Generating {i}/{len(questions)}: {record['question']['id']}")
                    started = time.perf_counter()
                    try:
                        if not record["hits"]:
                            raise ValueError("No passages retrieved")
                        abstention = identifier_abstention(record["question"]["question"], record["hits"])
                        trial = ({"answer": abstention, "done_reason": "identifier_guard", "output_tokens": 0, "prompt_tokens": 0}
                                 if abstention else generate_trial(record["question"]["question"], record["hits"], args.model))
                        record.update(trial)
                        if not trial["answer"] or trial["done_reason"] == "length":
                            record["answer_warning"] = "Empty or truncated answer; do not treat as a complete response."
                        else:
                            record["raw_answer"] = trial["answer"]
                            record["answer"], quotes = safe_answer(record["question"]["question"], record["hits"], trial["answer"])
                            record["quote_guard"] = {"triggered": bool(quotes), "unmatched_quotes": quotes}
                    except Exception as error:
                        record["answer_error"] = f"{type(error).__name__}: {error}"
                    record["generation_seconds"] = round(time.perf_counter() - started, 3)
                    write_json(path, result)
            result["status"] = "complete_with_answer_warnings" if any("answer_error" in r or "answer_warning" in r for r in result["cases"]) else "complete"
        except (Exception, KeyboardInterrupt) as error:
            result["status"] = "failed"
            result["error"] = f"{type(error).__name__}: {error}"
            write_json(path, result)
            raise
        write_json(path, result)
        print("Held-out run saved:", path)
        print("No answer key or relevance labels were loaded. Review and score only after the run.")


if __name__ == "__main__":
    main()
