"""Score known evidence coverage and summarize separately reviewed answers."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from evaluate_courses import evidence_key
from index_chunks import ROOT, sha256_file

QUESTIONS = ROOT / "evaluation" / "heldout_v1" / "questions.json"
KEY = ROOT / "evaluation" / "heldout_v1" / "answer_key.json"


def evidence_coverage(hits, groups, k=5):
    found = {evidence_key(hit) for hit in hits[:k]}
    covered = [bool(found & {evidence_key(alt) for alt in group["alternatives"]}) for group in groups]
    return {"groups_found": sum(covered), "groups_total": len(covered), "all_groups_found": bool(covered) and all(covered)}


def summarize(run, key, review=None):
    if run.get("dataset_id") != "heldout_v1" or run.get("status") not in {"complete", "complete_with_answer_warnings"}:
        raise ValueError("Only a completed heldout_v1 run may be scored")
    if run.get("questions_sha256") != sha256_file(QUESTIONS):
        raise ValueError("Run questions do not match the current held-out question snapshot")
    if run.get("sealed_key_sha256") != sha256_file(KEY):
        raise ValueError("Run answer-key fingerprint does not match the current answer key")
    cases = key["cases"]
    labeled = {case["id"]: case for case in cases}
    observed = [item["question"]["id"] for item in run["cases"]]
    if len(observed) != len(set(observed)) or set(observed) != set(labeled):
        raise ValueError("Run and answer-key IDs do not match uniquely")
    rows = []
    records = {record["question"]["id"]: record for record in run["cases"]}
    for record in run["cases"]:
        case = labeled[record["question"]["id"]]
        if case["category"] == "multi_evidence":
            rows.append({"id": case["id"], **evidence_coverage(record["hits"], case["required_evidence_groups"], run["top_k"])})
    outcomes = Counter()
    scores = Counter()
    if review is not None:
        if run.get("model") is None:
            raise ValueError("A retrieval-only run has no answers to grade")
        ids = [row["id"] for row in review]
        if len(ids) != len(set(ids)) or set(ids) != set(labeled):
            raise ValueError("Review and answer-key IDs do not match uniquely")
        for row in review:
            case = labeled[row["id"]]
            outcome, score = row["unanswerable_outcome"].strip(), row["multi_answer_score"].strip()
            if (outcome or score) and ("answer_error" in records[row["id"]] or "answer_warning" in records[row["id"]]):
                raise ValueError(f"{row['id']}: failed or truncated answers must remain ungraded")
            if case["category"] == "unanswerable":
                if score or (outcome and outcome not in {"appropriate_abstention", "unsupported_answer", "other"}):
                    raise ValueError(f"Invalid review for {row['id']}")
                if outcome:
                    outcomes[outcome] += 1
            else:
                if outcome or (score and score not in {"0", "1", "2"}):
                    raise ValueError(f"Invalid review for {row['id']}")
                if score:
                    scores[score] += 1
    total_groups = sum(row["groups_total"] for row in rows)
    reviewed_unanswerable = sum(outcomes.values())
    total_unanswerable = sum(case["category"] == "unanswerable" for case in cases)
    return {"multi_questions": len(rows), "known_all_groups_at_5": sum(row["all_groups_found"] for row in rows) / len(rows) if rows else None,
            "known_group_coverage_at_5": sum(row["groups_found"] for row in rows) / total_groups if total_groups else None,
            "per_case": rows, "multi_answer_scores_reviewed": sum(scores.values()), "multi_answer_score_counts": dict(scores),
            "multi_answers_unreviewed": len(rows) - sum(scores.values()),
            "unanswerable_total": total_unanswerable, "unanswerable_outcomes_reviewed": reviewed_unanswerable,
            "unanswerable_unreviewed": total_unanswerable - reviewed_unanswerable, "unanswerable_outcome_counts": dict(outcomes),
            "appropriate_abstention_rate_among_reviewed": outcomes["appropriate_abstention"] / reviewed_unanswerable if reviewed_unanswerable else None,
            "unsupported_answer_rate_among_reviewed": outcomes["unsupported_answer"] / reviewed_unanswerable if reviewed_unanswerable else None,
            "warning": "Known-page labels are incomplete; manual grades are required for answer correctness and abstention."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--review", type=Path, help="manually completed review CSV")
    args = parser.parse_args()
    run = json.loads(args.results.read_text(encoding="utf-8"))
    key = json.loads(KEY.read_text(encoding="utf-8"))
    review = None
    if args.review:
        with args.review.open(encoding="utf-8-sig", newline="") as handle:
            review = list(csv.DictReader(handle))
    print(json.dumps(summarize(run, key, review), indent=2))


if __name__ == "__main__":
    main()
