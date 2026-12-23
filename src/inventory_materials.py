"""Inventory course materials without reading or executing their contents."""

import csv
import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from observability import cli_trace, traced

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "materials"
OUTPUT = ROOT / "processed" / "inventory"
DOCUMENTS = {".pdf", ".ppt", ".pptx", ".doc", ".docx", ".txt", ".md"}
EXCLUDED_DIRS = {".git", ".svn", "node_modules", "__pycache__", ".venv", "venv", "build", "dist", "bin", "obj", ".vs", "vendor", "vendors", "third_party", "third-party", "thirdparty", "site-packages", "bower_components", ".github"}
DATASET_DIRS = {"data", "dataset", "datasets", "labels", "annotations"}
GENERATED_DIRS = {"outputs", "checkpoints"}
DEPENDENCY_NAMES = re.compile(r"^(?:googletest|google-test|gtest|segment-anything-2)(?:[-_].*)?$", re.I)
PATTERNS = {
    "exam": r"\b(exam|exams|midterm|midterms|finals?|past[ _-]*(?:papers?|years?))\b",
    "solution": r"\b(solutions?|answers?|answer[ _-]*keys?)\b",
    "tutorial": r"\b(tutorials?|recitations?)\b",
    "lecture": r"\b(lectures?|slides?|notes?)\b",
    "assignment": r"\b(assignments?|homework|quizzes|quiz)\b",
}


def classify(path):
    parts = path.parts
    flags = []
    semester = re.fullmatch(r"Y(\d+)S(\d+)", parts[0], re.I) if parts else None
    if not semester:
        flags.append("unrecognized year/semester path")
    course = parts[1] if len(parts) >= 3 else ""
    if not re.fullmatch(r"[A-Za-z]{2,}\d{3,}[A-Za-z]*", course):
        flags.append("course code missing or unverified")
    context = " / ".join(parts[2:]).replace("_", " ")
    labels = [name for name, pattern in PATTERNS.items() if re.search(pattern, context, re.I)]
    if not labels:
        flags.append("document type unclear from path")
    else:
        flags.append("document type inferred from path; contents not checked")
    if "solution" in labels:
        flags.append("solution label inferred; mixed question/solution content possible")
    directories = [part.lower() for part in parts[2:-1]]
    if any(part in EXCLUDED_DIRS or DEPENDENCY_NAMES.fullmatch(part) for part in directories):
        decision, reason = "exclude", "dependency, cache, or build directory"
    elif any(part in DATASET_DIRS for part in directories):
        decision, reason = "exclude", "dataset, labels, or annotations directory"
    elif any(part in GENERATED_DIRS for part in directories):
        decision, reason = "exclude", "generated outputs or checkpoints directory"
    elif path.suffix.lower() not in DOCUMENTS:
        decision, reason = "exclude", "file type outside initial document baseline"
    elif "exam" in labels:
        decision, reason = "defer", "exam or past paper: review separately before ingestion"
    else:
        decision, reason = "include", "supported document; candidate for extraction"
    from course_routing import normalize_course_code
    return {
        "relative_path": path.as_posix(), "year": semester.group(1) if semester else "",
        "semester": semester.group(2) if semester else "", "course": normalize_course_code(course) or course,
        "extension": path.suffix.lower(), "labels": "; ".join(labels),
        "decision": decision, "reason": reason, "flags": "; ".join(flags),
    }


@traced("inventory")
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    if not SOURCE.is_dir():
        raise SystemExit(f"Source directory not found: {SOURCE}")
    output.mkdir(parents=True, exist_ok=True)
    rows, errors = [], []

    def onerror(error):
        errors.append({"path": str(error.filename), "error": str(error)})

    for directory, dirs, files in os.walk(SOURCE, onerror=onerror, followlinks=False):
        dirs.sort()
        for name in list(dirs):
            full = Path(directory) / name
            try:
                linked = full.is_symlink() or bool(getattr(full.lstat(), "st_file_attributes", 0) & 0x400)
            except OSError as error:
                errors.append({"path": str(full.relative_to(SOURCE)), "error": str(error)})
                dirs.remove(name)
                continue
            if linked:
                errors.append({"path": str(full.relative_to(SOURCE)), "error": "linked directory not followed"})
                dirs.remove(name)
        for name in sorted(files):
            full = Path(directory) / name
            relative = full.relative_to(SOURCE)
            row = classify(relative)
            try:
                if full.is_symlink():
                    row.update(decision="exclude", reason="linked file not followed", size_bytes="")
                else:
                    row["size_bytes"] = full.stat().st_size
            except OSError as error:
                row.update(decision="error", reason=str(error), size_bytes="")
            rows.append(row)

    fields = ["relative_path", "year", "semester", "course", "extension", "labels", "decision", "reason", "flags", "size_bytes"]
    with (output / "files.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"total_files": len(rows), "decisions": dict(Counter(row["decision"] for row in rows)),
               "semesters": dict(Counter(f"Y{row['year']}S{row['semester']}" if row["year"] else "unknown" for row in rows)),
               "traversal_errors": errors}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    with cli_trace():
        main()
