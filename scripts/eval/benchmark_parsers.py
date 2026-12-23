"""Step 3A Multimodal Parser Bake-Off: pypdf vs. LiteParse (OCRia-nano-1.5) vs. Docling.

Benchmarks all three parsers on 5 representative NUS course PDFs (25 real pages total)
covering dense calculus/ODE formulas, NLP BLEU/MBR math, networking tables/diagrams,
Big O slides, and hardware cache figures. Saves full JSON + Markdown report to
``experiments/parser_bakeoff/<timestamp>/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from index_chunks import ROOT, write_json
from parser_benchmark import (
    ParserRunResult,
    aggregate_parser_results,
    parse_with_docling,
    parse_with_liteparse,
    parse_with_pypdf,
)

# 5 representative PDFs x 5 targeted pages = 25 real multimodal pages
DEFAULT_SAMPLE_SPECS: list[dict] = [
    {
        "label": "MA1521 Calculus/ODEs (Math Formulas & Figures)",
        "relative_path": "Y1S1/MA1521/Lecture slides/Lecture_22.pdf",
        "pages": [21, 22, 23, 24, 25],
    },
    {
        "label": "CS4248 Machine Translation (Broken Glyphs & Formulas)",
        "relative_path": "Y4S1/CS4248/Lecture slides/12. MT.pdf",
        "pages": [22, 23, 24, 48, 49],
    },
    {
        "label": "CS2105 Transport Layer (Protocol Tables & Diagrams)",
        "relative_path": "Y2S1/CS2105/Lecture Slides/Lec_4&5_Transport_Layer.pdf",
        "pages": [18, 19, 20, 21, 22],
    },
    {
        "label": "CS2040C Big O & Searching (Formal Definitions & Tables)",
        "relative_path": "Y2S1/CS2040C/Lecture Slides/L03a+Big+O+and+Searching.pdf",
        "pages": [19, 20, 21, 22, 23],
    },
    {
        "label": "CS2100 Cache Architecture (Hardware Diagrams & Bitfields)",
        "relative_path": "Y1S2/CS2100/Lecture Slides/Lect22_Cache1_full.pdf",
        "pages": [25, 26, 27, 28, 29],
    },
]


def build_docling_converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_opts = PdfPipelineOptions(
        do_table_structure=True,
        generate_picture_images=True,
        images_scale=1.5,
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_opts)}
    )


def format_markdown_report(summary: dict[str, dict], results: list[ParserRunResult]) -> str:
    lines = [
        "# Step 3A — Multimodal Parser Bake-Off Report",
        "",
        "| Parser | Pages | Retention | Total Time | Speed (pg/s) | Corrupted Glyphs | Tables | Images Extracted | Paired Captions | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in summary.items():
        lines.append(
            f"| **{name}** | {m['pages_parsed']} | {m['page_retention_rate']*100:.1f}% | "
            f"{m['total_seconds']:.2f}s | {m['pages_per_second']:.2f} | "
            f"{m['corrupted_glyphs']} | {m['table_count']} | {m['image_count']} | "
            f"{m['paired_caption_count']} | {m['errors']} |"
        )
    lines.extend(["", "## Per-Document Breakdown", ""])
    for r in results:
        status = f"ERROR: {r.error}" if r.error else f"{r.elapsed_seconds:.2f}s ({r.pages_per_second:.2f} pg/s)"
        lines.append(
            f"- **{r.parser}** | `{r.relative_path}` pages `{r.pages_requested}`: {status} | "
            f"chars={r.total_chars}, glyphs={r.corrupted_glyphs}, tables={r.table_count}, "
            f"images={r.image_count}, captions={r.paired_caption_count}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materials", type=Path, default=ROOT / "materials")
    parser.add_argument("--skip-docling", action="store_true")
    parser.add_argument("--skip-liteparse", action="store_true")
    parser.add_argument("--save", action="store_true",
                        help="Save JSON + Markdown report to experiments/parser_bakeoff/")
    args = parser.parse_args()

    results: list[ParserRunResult] = []
    docling_conv = None
    if not args.skip_docling:
        print("Initializing Docling DocumentConverter (first run downloads layout/table models)...", flush=True)
        docling_conv = build_docling_converter()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for spec in DEFAULT_SAMPLE_SPECS:
            rel = spec["relative_path"]
            pdf_path = args.materials / rel
            if not pdf_path.exists():
                print(f"SKIP missing PDF: {pdf_path}", flush=True)
                continue
            pages = spec["pages"]
            print(
                f"\n--- {spec['label']} ({rel}, pages {pages}) ---", flush=True)

            r_pypdf = parse_with_pypdf(pdf_path, pages, relative_path=rel)
            results.append(r_pypdf)
            print(
                f"  pypdf     : {r_pypdf.elapsed_seconds:5.2f}s | glyphs={r_pypdf.corrupted_glyphs} "
                f"| tables={r_pypdf.table_count} | imgs={r_pypdf.image_count} | captions={r_pypdf.paired_caption_count}",
                flush=True,
            )

            if not args.skip_liteparse:
                r_lp = parse_with_liteparse(
                    pdf_path, pages, relative_path=rel, ocr_backend="ocria-nano",
                    image_output_dir=tmp_dir / "liteparse_imgs" / pdf_path.stem,
                )
                results.append(r_lp)
                print(
                    f"  liteparse : {r_lp.elapsed_seconds:5.2f}s | glyphs={r_lp.corrupted_glyphs} "
                    f"| tables={r_lp.table_count} | imgs={r_lp.image_count} | captions={r_lp.paired_caption_count}"
                    + (f" | ERR={r_lp.error}" if r_lp.error else ""),
                    flush=True,
                )

            if not args.skip_docling:
                r_doc = parse_with_docling(
                    pdf_path, pages, relative_path=rel,
                    image_output_dir=tmp_dir / "docling_imgs" / pdf_path.stem,
                    converter=docling_conv,
                )
                results.append(r_doc)
                print(
                    f"  docling   : {r_doc.elapsed_seconds:5.2f}s | glyphs={r_doc.corrupted_glyphs} "
                    f"| tables={r_doc.table_count} | imgs={r_doc.image_count} | captions={r_doc.paired_caption_count}"
                    + (f" | ERR={r_doc.error}" if r_doc.error else ""),
                    flush=True,
                )

    summary = aggregate_parser_results(results)
    report_md = format_markdown_report(summary, results)
    print("\n" + report_md, flush=True)

    if args.save:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        out_dir = ROOT / "experiments" / "parser_bakeoff" / run_id
        out_dir.mkdir(parents=True, exist_ok=False)
        write_json(out_dir / "results.json", {
            "timestamp_utc": run_id,
            "summary": summary,
            "runs": [r.to_dict() for r in results],
        })
        (out_dir / "report.md").write_text(report_md, encoding="utf-8")
        print(f"Saved parser bake-off report to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
