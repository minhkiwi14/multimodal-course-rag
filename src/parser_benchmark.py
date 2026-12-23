"""Multimodal PDF parser adapters and objective quality metrics for Step 3A bake-off.

Compares three local document parsers on the same set of PDF pages:
  1. pypdf       — Current production text-only baseline
  2. liteparse   — LlamaIndex LiteParse backed by OCRia-nano-1.5 (CPU ONNX)
  3. docling     — IBM Docling (layout analysis + TableFormer + cropped original pictures + paired captions)

Every adapter returns a uniform ``ParserRunResult`` so throughput, page retention,
table structure preservation, original image extraction, caption pairing, and
corrupted-glyph rate can be compared apples-to-apples.
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from pypdf import PdfReader

_MD_TABLE_SEP_RE = re.compile(
    r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$", re.MULTILINE)
_CAPTION_LINE_RE = re.compile(
    r"(?im)^\s*(?:fig(?:ure)?|table|diagram|chart|exhibit)\s*\.?\s*\d+[\s:.-]")


@dataclass
class ParserRunResult:
    parser: str
    relative_path: str
    pages_requested: list[int]
    pages_parsed: int
    non_empty_pages: int
    elapsed_seconds: float
    pages_per_second: float
    total_chars: int
    corrupted_glyphs: int
    table_count: int
    image_count: int
    paired_caption_count: int
    page_samples: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def count_markdown_tables(text: str) -> int:
    """Count Markdown table separator rows (each represents one structured Markdown table)."""
    if not text:
        return 0
    return len(_MD_TABLE_SEP_RE.findall(text))


def count_corrupted_glyphs(text: str) -> int:
    """Count Unicode replacement characters (U+FFFD) and private-use garbage glyphs."""
    if not text:
        return 0
    return sum(1 for ch in text if ch == "\ufffd" or ("\ue000" <= ch <= "\uf8ff"))


def count_caption_mentions(text: str) -> int:
    """Count lines starting with explicit Figure/Table/Diagram caption prefixes."""
    if not text:
        return 0
    return len(_CAPTION_LINE_RE.findall(text))


def format_target_pages(pages: Sequence[int]) -> str:
    """Format 1-based page numbers into a compact comma-separated string for LiteParse."""
    return ",".join(str(int(p)) for p in sorted(set(pages)))


def parse_with_pypdf(pdf_path: Path, pages: Sequence[int], relative_path: str = "") -> ParserRunResult:
    """Baseline extractor matching current production ``pypdf`` ingestion."""
    req = sorted(set(int(p) for p in pages))
    started = time.perf_counter()
    try:
        reader = PdfReader(str(pdf_path))
        total_pages = len(reader.pages)
        valid_pages = [p for p in req if 1 <= p <= total_pages]
        texts: list[str] = []
        image_count = 0
        non_empty = 0
        samples: list[dict[str, Any]] = []

        for page_num in valid_pages:
            page = reader.pages[page_num - 1]
            text = (page.extract_text() or "").strip()
            texts.append(text)
            if len(text) >= 20:
                non_empty += 1
            try:
                image_count += len(page.images)
            except Exception:
                pass
            samples.append(
                {"page": page_num, "chars": len(text), "preview": text[:280]})

        elapsed = max(time.perf_counter() - started, 1e-6)
        combined = "\n\n".join(texts)
        return ParserRunResult(
            parser="pypdf",
            relative_path=relative_path or pdf_path.name,
            pages_requested=valid_pages,
            pages_parsed=len(valid_pages),
            non_empty_pages=non_empty,
            elapsed_seconds=round(elapsed, 3),
            pages_per_second=round(len(valid_pages) / elapsed, 2),
            total_chars=len(combined),
            corrupted_glyphs=count_corrupted_glyphs(combined),
            table_count=count_markdown_tables(combined),
            image_count=image_count,
            paired_caption_count=0,  # pypdf cannot pair captions with extracted images
            page_samples=samples,
        )
    except Exception as exc:
        elapsed = max(time.perf_counter() - started, 1e-6)
        return ParserRunResult(
            parser="pypdf",
            relative_path=relative_path or pdf_path.name,
            pages_requested=req,
            pages_parsed=0,
            non_empty_pages=0,
            elapsed_seconds=round(elapsed, 3),
            pages_per_second=0.0,
            total_chars=0,
            corrupted_glyphs=0,
            table_count=0,
            image_count=0,
            paired_caption_count=0,
            error=str(exc),
        )


def parse_with_liteparse(
    pdf_path: Path,
    pages: Sequence[int],
    relative_path: str = "",
    ocr_backend: str = "ocria-nano",
    image_output_dir: Path | None = None,
) -> ParserRunResult:
    """Parse selected pages with LlamaIndex LiteParse (OCRia-nano-1.5 CPU backend)."""
    req = sorted(set(int(p) for p in pages))
    started = time.perf_counter()
    try:
        from liteparse import LiteParse

        kwargs: dict[str, Any] = {
            "target_pages": format_target_pages(req),
            "output_format": "markdown",
            "extract_blocks": True,
            "extract_images": True,
            "ocr_enabled": True,
            "ocr_backend": ocr_backend,
            "quiet": True,
        }
        if image_output_dir is not None:
            image_output_dir.mkdir(parents=True, exist_ok=True)
            kwargs["image_output_dir"] = str(image_output_dir)

        parser = LiteParse(**kwargs)
        result = parser.parse(str(pdf_path))

        texts: list[str] = []
        non_empty = 0
        samples: list[dict[str, Any]] = []
        block_tables = 0
        block_captions = 0

        for idx, page in enumerate(result.pages):
            md = (getattr(page, "markdown", None) or getattr(
                page, "text", None) or "").strip()
            texts.append(md)
            if len(md) >= 20:
                non_empty += 1
            for block in (getattr(page, "blocks", None) or []):
                btype = str(getattr(block, "block_type", "")
                            or getattr(block, "type", "")).lower()
                if "table" in btype:
                    block_tables += 1
                if "caption" in btype:
                    block_captions += 1
            pnum = req[idx] if idx < len(req) else idx + 1
            samples.append(
                {"page": pnum, "chars": len(md), "preview": md[:280]})

        elapsed = max(time.perf_counter() - started, 1e-6)
        combined = "\n\n".join(texts)
        images = list(getattr(result, "images", None) or [])
        md_tables = count_markdown_tables(combined)
        return ParserRunResult(
            parser=f"liteparse ({ocr_backend})",
            relative_path=relative_path or pdf_path.name,
            pages_requested=req,
            pages_parsed=len(result.pages),
            non_empty_pages=non_empty,
            elapsed_seconds=round(elapsed, 3),
            pages_per_second=round(len(result.pages) / elapsed, 2),
            total_chars=len(combined),
            corrupted_glyphs=count_corrupted_glyphs(combined),
            table_count=max(md_tables, block_tables),
            image_count=len(images),
            paired_caption_count=block_captions,
            page_samples=samples,
        )
    except Exception as exc:
        elapsed = max(time.perf_counter() - started, 1e-6)
        return ParserRunResult(
            parser=f"liteparse ({ocr_backend})",
            relative_path=relative_path or pdf_path.name,
            pages_requested=req,
            pages_parsed=0,
            non_empty_pages=0,
            elapsed_seconds=round(elapsed, 3),
            pages_per_second=0.0,
            total_chars=0,
            corrupted_glyphs=0,
            table_count=0,
            image_count=0,
            paired_caption_count=0,
            error=str(exc),
        )


def parse_with_docling(
    pdf_path: Path,
    pages: Sequence[int],
    relative_path: str = "",
    image_output_dir: Path | None = None,
    converter: Any = None,
) -> ParserRunResult:
    """Parse selected pages with IBM Docling (layout + tables + cropped pictures + paired captions)."""
    req = sorted(set(int(p) for p in pages))
    started = time.perf_counter()
    try:
        if converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            pipeline_opts = PdfPipelineOptions(
                do_table_structure=True,
                generate_picture_images=True,
                images_scale=1.5,
            )
            converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_opts)}
            )

        page_range = (min(req), max(req))
        conv_result = converter.convert(str(pdf_path), page_range=page_range)
        doc = conv_result.document

        req_set = set(req)
        page_markdowns: dict[int, str] = {}
        for pnum in req:
            try:
                page_md = doc.export_to_markdown(page_no=pnum).strip()
            except TypeError:
                page_md = ""
            page_markdowns[pnum] = page_md

        # Fallback if export_to_markdown(page_no=...) isn't supported in a specific version
        full_md = doc.export_to_markdown().strip()
        if not any(page_markdowns.values()) and full_md:
            page_markdowns[req[0]] = full_md

        non_empty = sum(1 for md in page_markdowns.values() if len(md) >= 20)
        samples = [{"page": p, "chars": len(
            md), "preview": md[:280]} for p, md in page_markdowns.items()]

        tables = [
            t for t in getattr(doc, "tables", [])
            if not getattr(t, "prov", None) or any(getattr(pr, "page_no", None) in req_set for pr in t.prov)
        ]
        pictures = [
            pic for pic in getattr(doc, "pictures", [])
            if not getattr(pic, "prov", None) or any(getattr(pr, "page_no", None) in req_set for pr in pic.prov)
        ]

        paired_captions = 0
        saved_images = 0
        for idx, pic in enumerate(pictures, 1):
            cap = ""
            if hasattr(pic, "caption_text"):
                try:
                    cap = str(pic.caption_text(doc) or "").strip()
                except Exception:
                    cap = ""
            if cap:
                paired_captions += 1
            if image_output_dir is not None and hasattr(pic, "get_image"):
                try:
                    img = pic.get_image(doc)
                    if img is not None:
                        image_output_dir.mkdir(parents=True, exist_ok=True)
                        img.save(image_output_dir /
                                 f"{pdf_path.stem}_fig{idx}.png")
                        saved_images += 1
                except Exception:
                    pass

        elapsed = max(time.perf_counter() - started, 1e-6)
        combined = "\n\n".join(page_markdowns.values()) or full_md
        return ParserRunResult(
            parser="docling",
            relative_path=relative_path or pdf_path.name,
            pages_requested=req,
            pages_parsed=len(req),
            non_empty_pages=non_empty,
            elapsed_seconds=round(elapsed, 3),
            pages_per_second=round(len(req) / elapsed, 2),
            total_chars=len(combined),
            corrupted_glyphs=count_corrupted_glyphs(combined),
            table_count=max(len(tables), count_markdown_tables(combined)),
            image_count=max(len(pictures), saved_images),
            paired_caption_count=paired_captions,
            page_samples=samples,
        )
    except Exception as exc:
        elapsed = max(time.perf_counter() - started, 1e-6)
        return ParserRunResult(
            parser="docling",
            relative_path=relative_path or pdf_path.name,
            pages_requested=req,
            pages_parsed=0,
            non_empty_pages=0,
            elapsed_seconds=round(elapsed, 3),
            pages_per_second=0.0,
            total_chars=0,
            corrupted_glyphs=0,
            table_count=0,
            image_count=0,
            paired_caption_count=0,
            error=str(exc),
        )


def aggregate_parser_results(results: Sequence[ParserRunResult]) -> dict[str, dict[str, Any]]:
    """Aggregate per-document results into a side-by-side summary keyed by parser name."""
    grouped: dict[str, list[ParserRunResult]] = {}
    for item in results:
        grouped.setdefault(item.parser, []).append(item)

    summary: dict[str, dict[str, Any]] = {}
    for parser_name, items in grouped.items():
        pages_parsed = sum(i.pages_parsed for i in items)
        non_empty = sum(i.non_empty_pages for i in items)
        elapsed = sum(i.elapsed_seconds for i in items)
        errors = sum(1 for i in items if i.error)
        summary[parser_name] = {
            "documents": len(items),
            "errors": errors,
            "pages_parsed": pages_parsed,
            "non_empty_pages": non_empty,
            "page_retention_rate": round(non_empty / pages_parsed, 4) if pages_parsed else 0.0,
            "total_seconds": round(elapsed, 2),
            "pages_per_second": round(pages_parsed / elapsed, 2) if elapsed > 0 else 0.0,
            "total_chars": sum(i.total_chars for i in items),
            "corrupted_glyphs": sum(i.corrupted_glyphs for i in items),
            "table_count": sum(i.table_count for i in items),
            "image_count": sum(i.image_count for i in items),
            "paired_caption_count": sum(i.paired_caption_count for i in items),
        }
    return summary
