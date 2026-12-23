"""Apply the quotation guard to an existing development run without rerunning the model."""

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from evaluate_courses import RUNS, write_review
from grounding_checks import safe_answer
from index_chunks import ROOT, sha256_file, write_json
from paths import resolve_code_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    source = json.loads(args.results.read_text(encoding="utf-8"))
    if source.get("dataset_id") != "course_starter_v1" or source.get("status") not in {"complete", "complete_with_answer_warnings"} or source.get("model") is None:
        raise ValueError("Expected a completed development generation run")
    result = copy.deepcopy(source)
    result["replay"] = {"original_results_sha256": sha256_file(args.results),
                        "grounding_code_sha256": sha256_file(resolve_code_file("grounding_checks.py")),
                        "replay_code_sha256": sha256_file(Path(__file__)),
                        "description": "Deterministic guard replay; retrieval and model generation were not rerun."}
    for record in result["cases"]:
        if record.get("answer_error") or record.get("answer_warning"):
            continue
        original = record["answer"]
        answer, quotes = safe_answer(record["case"]["question"], record["hits"], original)
        record["raw_answer"] = original
        record["answer"] = answer
        record["quote_guard"] = {"triggered": bool(quotes), "unmatched_quotes": quotes}
    folder = RUNS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "results.json", result)
    write_review(folder / "answer_review.csv", result["cases"])
    print("Guard replay saved:", folder / "results.json")
    print("Review template:", folder / "answer_review.csv")
    print("Guarded answers:", sum(record.get("quote_guard", {}).get("triggered", False) for record in result["cases"]))


if __name__ == "__main__":
    main()
