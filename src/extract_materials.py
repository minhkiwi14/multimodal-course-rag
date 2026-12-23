"""Extract included documents into source-linked JSON Lines records."""

import csv
import json
import logging
import os
import posixpath
import re
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

from pypdf import PdfReader

from observability import cli_trace, traced
from progress import Progress

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "materials"
INVENTORY = ROOT / "processed" / "inventory" / "files.csv"
OUTPUT = ROOT / "processed" / "extracted"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def office_text(element, paragraph_tag, text_tag):
    lines = []
    for paragraph in element.iter(paragraph_tag):
        text = "".join(node.text or "" for node in paragraph.iter(text_tag))
        if text.strip():
            lines.append(text)
    return "\n".join(lines)


def extract_file(path):
    """Yield (unit type, number, text, error); a null number means unavailable."""
    extension = path.suffix.lower()
    if extension == ".pdf":
        reader = PdfReader(path)
        if reader.is_encrypted and reader.decrypt("") == 0:
            raise ValueError("PDF is password-protected")
        if not reader.pages:
            raise ValueError("PDF has no pages")
        for number in range(len(reader.pages)):
            try:
                yield "page", number + 1, reader.pages[number].extract_text() or "", None
            except Exception as error:
                yield "page", number + 1, "", f"{type(error).__name__}: {error}"
    elif extension == ".pptx":
        with zipfile.ZipFile(path) as archive:
            presentation = ET.fromstring(archive.read("ppt/presentation.xml"))
            relationships = ET.fromstring(
                archive.read("ppt/_rels/presentation.xml.rels"))
            targets = {item.get("Id"): item.get("Target")
                       for item in relationships}
            slides = list(presentation.iter(f"{{{P}}}sldId"))
            if not slides:
                raise ValueError("PowerPoint has no slides")
            for number, slide in enumerate(slides, 1):
                try:
                    target = targets[slide.attrib[f"{{{R}}}id"]]
                    name = posixpath.normpath(posixpath.join("ppt", target.lstrip(
                        "/"))) if not target.startswith("/") else target.lstrip("/")
                    root = ET.fromstring(archive.read(name))
                    yield "slide", number, office_text(root, f"{{{A}}}p", f"{{{A}}}t"), None
                except Exception as error:
                    yield "slide", number, "", f"{type(error).__name__}: {error}"
    elif extension == ".docx":
        with zipfile.ZipFile(path) as archive:
            document = ET.fromstring(archive.read("word/document.xml"))
            yield "document", None, office_text(document, f"{{{W}}}p", f"{{{W}}}t"), None
    elif extension in {".txt", ".md"}:
        data = path.read_bytes()
        text = data.decode(
            "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
        yield "document", None, text, None
    else:
        raise ValueError(
            f"Unsupported format {extension}; convert legacy Office documents first")


def safe_source(relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Inventory path is not a safe relative path")
    source = SOURCE.resolve()
    full = SOURCE / path
    if not full.resolve().is_relative_to(source):
        raise ValueError("Source path resolves outside materials")
    for component in (full, *full.parents):
        if component == SOURCE.parent:
            break
        if component.is_symlink() or getattr(component.lstat(), "st_file_attributes", 0) & 0x400:
            raise ValueError("Linked source paths are not followed")
    return full


@traced("extraction")
def run_extraction(progress):
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with INVENTORY.open(encoding="utf-8-sig", newline="") as inventory:
        total = sum(row["decision"] == "include" for row in csv.DictReader(inventory))
    with INVENTORY.open(encoding="utf-8-sig", newline="") as source, \
            (OUTPUT / "documents.jsonl.tmp").open("w", encoding="utf-8") as documents, \
            (OUTPUT / "issues.jsonl.tmp").open("w", encoding="utf-8") as issues:
        for row in csv.DictReader(source):
            if row["decision"] != "include":
                continue
            counts["included_files"] += 1
            progress.update(f"file {counts['included_files']:,}/{total:,}: {row['relative_path']}")
            metadata = {key: row[key] for key in (
                "relative_path", "year", "semester", "course", "labels", "flags")}
            successful, problematic = 0, 0

            def issue(kind, message, unit_type=None, unit_number=None):
                nonlocal problematic
                problematic += 1
                counts[kind] += 1
                issues.write(json.dumps({**metadata, "kind": kind, "unit_type": unit_type,
                                         "unit_number": unit_number, "message": message}, ensure_ascii=False) + "\n")

            try:
                for unit_type, number, text, error in extract_file(safe_source(row["relative_path"])):
                    progress.update(f"file {counts['included_files']:,}/{total:,}: {row['relative_path']} ({unit_type} {number})")
                    if error:
                        issue("unit_error", error, unit_type, number)
                    elif not text.strip():
                        issue(
                            "empty_unit", "No text extracted; may be image-based or blank", unit_type, number)
                    else:
                        documents.write(json.dumps({**metadata, "unit_type": unit_type, "unit_number": number,
                                                    "text": text}, ensure_ascii=False) + "\n")
                        successful += 1
                        counts["text_units"] += 1
            except Exception as error:
                issue("file_error", f"{type(error).__name__}: {error}")
            counts["complete_files" if successful and not problematic else "partial_files" if successful else "failed_or_empty_files"] += 1
    os.replace(OUTPUT / "documents.jsonl.tmp", OUTPUT / "documents.jsonl")
    os.replace(OUTPUT / "issues.jsonl.tmp", OUTPUT / "issues.jsonl")
    summary = dict(counts)
    (OUTPUT / "summary.json").write_text(json.dumps(summary,
                                                    indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    with Progress("extraction") as progress:
        run_extraction(progress)


if __name__ == "__main__":
    with cli_trace():
        main()
