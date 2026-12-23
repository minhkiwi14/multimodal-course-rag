"""Summarize human answer scores without treating unreviewed answers as correct."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def score(rows):
    counts = Counter()
    citation_counts = Counter()
    total = 0
    for row in rows:
        citation = row.get("citation_support", "").strip().lower()
        if citation:
            if citation not in {"fully", "partially", "unsupported", "uncited"}:
                raise ValueError(f"Invalid citation support for {row['id']}: {citation}")
            citation_counts[citation] += 1
        value = row.get("correctness_0_1_2", "").strip()
        if value:
            if value not in {"0", "1", "2"}:
                raise ValueError(f"Invalid correctness score for {row['id']}: {value}")
            counts[value] += 1
            total += int(value)
    graded = sum(counts.values())
    return {"cases": len(rows), "graded_answers": graded, "ungraded_answers": len(rows)-graded,
            "scores": {str(i): counts[str(i)] for i in range(3)},
            "mean_score_out_of_2": total / graded if graded else None,
            "fully_correct_rate_among_graded": counts["2"] / graded if graded else None,
            "citation_support_reviewed": sum(citation_counts.values()),
            "citation_support_counts": {label: citation_counts[label] for label in ("fully", "partially", "unsupported", "uncited")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_csv", type=Path)
    args = parser.parse_args()
    with args.review_csv.open(encoding="utf-8-sig", newline="") as handle:
        print(json.dumps(score(list(csv.DictReader(handle))), indent=2))


if __name__ == "__main__":
    main()
