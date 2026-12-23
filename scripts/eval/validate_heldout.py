"""Audit held-out labels and corpus references without running retrieval or generation."""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from index_chunks import ROOT, sha256_file, write_json

DIRECTORY = ROOT / "evaluation" / "heldout_v1"
QUESTIONS = DIRECTORY / "questions.json"
KEY = DIRECTORY / "answer_key.json"
CHUNKS = ROOT / "processed" / "chunks_refined" / "chunks.jsonl"
EXTRACTED = ROOT / "processed" / "extracted" / "documents.jsonl"
DEVELOPMENT = ROOT / "evaluation" / "course_starter_v1.json"
MANIFEST = ROOT / "indexes" / "course_materials_refined" / "manifest.json"


def normalized_question(text):
    return " ".join(text.casefold().split())


def validate_structure(questions, key, development):
    queries = questions["questions"]
    cases = key["cases"]
    query_ids = [q["id"] for q in queries]
    case_ids = [c["id"] for c in cases]
    if len(query_ids) != len(set(query_ids)) or len(case_ids) != len(set(case_ids)) or set(query_ids) != set(case_ids):
        raise ValueError("Question and answer-key IDs must be unique and match")
    categories = Counter(c["category"] for c in cases)
    if categories != {"multi_evidence": 6, "unanswerable": 6}:
        raise ValueError("Expected six multi-evidence and six unanswerable cases")
    dev_questions = {normalized_question(q["question"]) for q in development["cases"]}
    if any(normalized_question(q["question"]) in dev_questions for q in queries):
        raise ValueError("Held-out question exactly duplicates a development question")
    courses = {q["id"]: q["course"] for q in queries}
    for case in cases:
        if case["category"] == "multi_evidence":
            groups = case.get("required_evidence_groups", [])
            if len(groups) < 2 or any(not group.get("alternatives") for group in groups):
                raise ValueError(f"{case['id']}: at least two nonempty evidence groups are required")
            page_sets = [{(a["path"], a["unit_type"], a["unit_number"]) for a in g["alternatives"]} for g in groups]
            if set.intersection(*page_sets):
                raise ValueError(f"{case['id']}: a single labeled page covers every evidence group")
            for group in groups:
                for item in group["alternatives"]:
                    if Path(item["path"]).parts[1] != courses[case["id"]]:
                        raise ValueError(f"{case['id']}: evidence course folder does not match the question")
    return queries, cases


def main():
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    key = json.loads(KEY.read_text(encoding="utf-8"))
    development = json.loads(DEVELOPMENT.read_text(encoding="utf-8"))
    queries, cases = validate_structure(questions, key, development)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("input_sha256") != sha256_file(CHUNKS):
        raise ValueError("Indexed chunk file does not match the index manifest")
    terms = [term for case in cases for term in case.get("audit_terms", [])]
    refs = {(alt["path"], alt["unit_type"], alt["unit_number"])
            for case in cases for group in case.get("required_evidence_groups", []) for alt in group["alternatives"]}
    source_counts = Counter()
    term_counts = {"indexed_chunks": Counter(), "extracted_units": Counter()}
    totals = {}
    for label, path in (("indexed_chunks", CHUNKS), ("extracted_units", EXTRACTED)):
        print(f"Auditing {label}...", flush=True)
        total = 0
        with path.open(encoding="utf-8") as source:
            for line in source:
                item = json.loads(line)
                total += 1
                if total % 10000 == 0:
                    print(f"  {label}: {total:,} records checked", flush=True)
                text = item["text"].casefold()
                for term in terms:
                    if term.casefold() in text:
                        term_counts[label][term] += 1
                if label == "indexed_chunks":
                    source_key = (item["relative_path"], item["unit_type"], item["unit_number"])
                    if source_key in refs:
                        source_counts[source_key] += 1
        totals[label] = total
    missing = refs - set(source_counts)
    if missing:
        raise ValueError(f"Labeled evidence pages absent from indexed chunks: {sorted(missing)}")
    if any(term_counts[label][term] for label in term_counts for term in terms):
        raise ValueError("A synthetic audit identifier appears in the scanned corpus; revise that case")
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "questions": len(queries),
              "category_counts": dict(Counter(c["category"] for c in cases)),
              "questions_sha256": sha256_file(QUESTIONS), "key_sha256": sha256_file(KEY),
              "indexed_chunks_sha256": sha256_file(CHUNKS), "extracted_units_sha256": sha256_file(EXTRACTED),
              "index_manifest_sha256": sha256_file(MANIFEST), "scanned_records": totals,
              "literal_term_matches": {label: {term: term_counts[label][term] for term in terms} for label in term_counts},
              "labeled_evidence_page_count": len(refs),
              "limitations": "Literal search only; no proof of absence from excluded, failed, image-only, newly added, or semantically equivalent materials. Evidence labels are incomplete. No test question was submitted to retrieval or generation."}
    write_json(DIRECTORY / "audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
