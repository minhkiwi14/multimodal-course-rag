"""Multimodal PDF parser & chunker (Step 3B) built on LiteParse + OCRia-nano-1.5.

Solves three core limitations of plain text chunking:
  1. Atomic Tables       — Markdown tables are never split mid-row; each table is emitted as
                           its own ``asset_type="table"`` parent with its section heading.
  2. Original Images     — Embedded figures are saved losslessly as original PNGs under
                           ``processed/assets/<doc_hash>/`` (never regenerated) while filtering
                           out tiny decorative icons and repeated slide-template logos.
  3. Caption Preservation — Each image is spatially paired with its nearest explicit caption
                           block (e.g. ``Figure 1: ...``) or nearest slide heading + adjacent
                           context, stored in ``ParentStore`` (``db_text``) with ``asset_type="image"``,
                           ``asset_path``, and ``caption``.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any, Sequence

from parent_store import ParentStore

_TABLE_SEP_RE = re.compile(
    r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$")
_EXPLICIT_CAPTION_RE = re.compile(
    r"(?i)^(?:fig(?:ure)?|diagram|chart|exhibit|table)\s*\.?\s*\d+[\s:.-]")


def _make_parent_id(relative_path: str, page_number: int, asset_type: str, index: int, content_key: str = "") -> str:
    raw = f"{relative_path}|{page_number}|{asset_type}|{index}|{content_key[:120]}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _doc_asset_folder(relative_path: str) -> str:
    return hashlib.sha256(relative_path.replace("\\", "/").encode("utf-8")).hexdigest()[:12]


def _is_table_row(line: str) -> bool:
    stripped = line.strip()
    return "|" in stripped and len(stripped) >= 3


def split_markdown_atomic(
    markdown: str,
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[dict[str, str]]:
    """Split Markdown into prose chunks and atomic (unsplit) table blocks.

    Returns a list of dicts: ``{"asset_type": "text" | "table", "heading": str, "text": str}``.
    """
    if not markdown or not markdown.strip():
        return []

    lines = markdown.splitlines()
    segments: list[dict[str, str]] = []
    current_heading = ""
    prose_buf: list[str] = []

    def _flush_prose(*, drop_heading_only: bool = False) -> None:
        nonlocal prose_buf
        block = "\n".join(prose_buf).strip()
        prose_buf = []
        if not block:
            return
        if drop_heading_only and all((not ln.strip() or _HEADING_RE.match(ln)) for ln in block.splitlines()):
            return
        for chunk in _split_prose(block, max_chars=max_chars, overlap=overlap):
            segments.append(
                {"asset_type": "text", "heading": current_heading, "text": chunk})

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            current_heading = heading_match.group(1).strip()

        # Detect start of a Markdown table: header row followed by separator row (| --- | --- |)
        if i + 1 < n and _is_table_row(line) and _TABLE_SEP_RE.match(lines[i + 1]):
            _flush_prose(drop_heading_only=True)
            table_lines = [line.rstrip(), lines[i + 1].rstrip()]
            j = i + 2
            while j < n and _is_table_row(lines[j]) and lines[j].strip():
                table_lines.append(lines[j].rstrip())
                j += 1
            table_md = "\n".join(table_lines).strip()
            if current_heading and not table_md.startswith("#"):
                table_text = f"## {current_heading}\n\n{table_md}"
            else:
                table_text = table_md
            segments.append(
                {"asset_type": "table", "heading": current_heading, "text": table_text})
            i = j
            continue

        prose_buf.append(line)
        i += 1

    _flush_prose()
    return segments


def _split_prose(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(length, start + max_chars)
        if end < length:
            # Prefer breaking on paragraph or newline boundary within the last 30% of the window
            min_break = start + int(max_chars * 0.65)
            para = text.rfind("\n\n", min_break, end)
            nl = text.rfind("\n", min_break, end)
            sp = text.rfind(" ", min_break, end)
            if para != -1:
                end = para
            elif nl != -1:
                end = nl
            elif sp != -1:
                end = sp
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _bbox_center_y(bbox: Any) -> float | None:
    if bbox is None:
        return None
    y = getattr(bbox, "y", None)
    h = getattr(bbox, "height", None)
    if y is None:
        return None
    return float(y) + (float(h) / 2.0 if h is not None else 0.0)


def _bbox_bottom(bbox: Any) -> float | None:
    if bbox is None:
        return None
    y = getattr(bbox, "y", None)
    h = getattr(bbox, "height", None)
    if y is None:
        return None
    return float(y) + (float(h) if h is not None else 0.0)


def pair_image_caption(
    image_bbox: Any,
    blocks: Sequence[Any],
    page_markdown: str = "",
) -> tuple[str, str]:
    """Pair an extracted figure with its best caption and slide heading.

    Returns ``(caption, nearby_context)``:
      1. Prefers an explicit ``caption`` layout block or ``Figure N: ...`` text block nearest
         vertically to ``image_bbox``.
      2. Falls back to the slide's primary ``heading`` + closest descriptive text block so
         lecture slides without formal "Figure 1:" captions remain searchable.
    """
    headings: list[str] = []
    explicit_captions: list[tuple[float, str]] = []
    body_blocks: list[tuple[float, str]] = []

    img_y = _bbox_center_y(image_bbox)
    img_bottom = _bbox_bottom(image_bbox)

    for block in blocks or []:
        kind = str(getattr(block, "kind", "") or getattr(
            block, "block_type", "")).lower()
        text = re.sub(
            r"\s+", " ", str(getattr(block, "text", "") or "")).strip()
        if not text or kind in ("page_header", "page_footer", "figure", "image"):
            continue
        if kind == "heading":
            headings.append(text)
            continue

        by = _bbox_center_y(getattr(block, "bbox", None))
        if img_bottom is not None and by is not None:
            dist = abs(by - img_bottom)
        elif img_y is not None and by is not None:
            dist = abs(by - img_y)
        else:
            dist = 9999.0

        if kind == "caption" or _EXPLICIT_CAPTION_RE.match(text):
            explicit_captions.append((dist, text))
        elif len(text) >= 12:
            body_blocks.append((dist, text))

    slide_heading = headings[0] if headings else ""
    if not slide_heading and page_markdown:
        for line in page_markdown.splitlines()[:6]:
            m = _HEADING_RE.match(line)
            if m:
                slide_heading = m.group(1).strip()
                break

    explicit_captions.sort(key=lambda item: item[0])
    body_blocks.sort(key=lambda item: item[0])

    if explicit_captions:
        caption = explicit_captions[0][1]
        context = " ".join(text for _, text in body_blocks[:2])
    elif slide_heading:
        caption = slide_heading
        context = " ".join(text for _, text in body_blocks[:2])
    elif body_blocks:
        caption = body_blocks[0][1][:160]
        context = " ".join(text for _, text in body_blocks[1:3])
    else:
        caption = "Embedded figure"
        context = ""

    return caption[:300], context[:600]


def is_meaningful_figure(
    image_obj: Any,
    min_pixel_dim: int = 96,
    min_bbox_pt: float = 55.0,
    skip_duplicates: bool = True,
) -> bool:
    """Filter out tiny decorative icons, bullets, and repeated slide-template logos."""
    if skip_duplicates and getattr(image_obj, "duplicate_of", None):
        return False

    width = getattr(image_obj, "width", None)
    height = getattr(image_obj, "height", None)
    if width is not None and height is not None:
        if int(width) < min_pixel_dim or int(height) < min_pixel_dim:
            return False

    bbox = getattr(image_obj, "bbox", None)
    if bbox is not None:
        bw = getattr(bbox, "width", None)
        bh = getattr(bbox, "height", None)
        if bw is not None and bh is not None and float(bw) < min_bbox_pt and float(bh) < min_bbox_pt:
            return False

    raw_bytes = getattr(image_obj, "bytes", None)
    path = getattr(image_obj, "path", None)
    if not raw_bytes and not (path and Path(path).exists()):
        return False
    return True


def compute_composite_figure_bbox(
    image_bbox: Any,
    blocks: Sequence[Any],
    page_width: float,
    page_height: float,
    callout_margin_pt: float = 48.0,
    padding_pt: float = 10.0,
) -> tuple[float, float, float, float] | None:
    """Compute a PDF-point crop box ``(x0, y0, x1, y1)`` covering an image plus nearby callouts.

    Merges ``image_bbox`` with any overlapping or adjacent annotation/callout text blocks
    (such as PowerPoint red arrows/labels drawn on top of a base diagram) while excluding
    slide headers, footers, titles, and unrelated full-column prose.
    """
    if image_bbox is None:
        return None
    ix = getattr(image_bbox, "x", None)
    iy = getattr(image_bbox, "y", None)
    iw = getattr(image_bbox, "width", None)
    ih = getattr(image_bbox, "height", None)
    if None in (ix, iy, iw, ih) or float(iw) <= 0 or float(ih) <= 0:
        return None

    x0, y0 = float(ix), float(iy)
    x1, y1 = x0 + float(iw), y0 + float(ih)

    # Expanded search zone around the original figure to catch callout labels & arrows
    zx0, zy0 = x0 - callout_margin_pt, y0 - callout_margin_pt
    zx1, zy1 = x1 + callout_margin_pt, y1 + callout_margin_pt

    for block in blocks or []:
        kind = str(getattr(block, "kind", "") or getattr(block, "block_type", "")).lower()
        if kind in ("page_header", "page_footer", "heading", "figure", "image"):
            continue
        bb = getattr(block, "bbox", None)
        if bb is None:
            continue
        bx = getattr(bb, "x", None)
        by = getattr(bb, "y", None)
        bw = getattr(bb, "width", None)
        bh = getattr(bb, "height", None)
        if None in (bx, by, bw, bh) or float(bw) <= 0 or float(bh) <= 0:
            continue
        bx0, by0 = float(bx), float(by)
        bx1, by1 = bx0 + float(bw), by0 + float(bh)

        # Skip huge multi-paragraph text blocks so only concise callouts/captions expand the crop
        if float(bh) > page_height * 0.45:
            continue
        if bx1 >= zx0 and bx0 <= zx1 and by1 >= zy0 and by0 <= zy1:
            x0 = min(x0, bx0)
            y0 = min(y0, by0)
            x1 = max(x1, bx1)
            y1 = max(y1, by1)

    x0 = max(0.0, x0 - padding_pt)
    y0 = max(0.0, y0 - padding_pt)
    x1 = min(float(page_width), x1 + padding_pt)
    y1 = min(float(page_height), y1 + padding_pt)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def render_composite_figure_png(
    pdf_doc: Any,
    page_number: int,
    image_bbox: Any,
    blocks: Sequence[Any],
    dpi: int = 200,
) -> tuple[bytes, int, int] | None:
    """Render a composited figure region (base image + vector arrows + text notes) as PNG bytes."""
    page_idx = page_number - 1
    if page_idx < 0 or page_idx >= len(pdf_doc):
        return None
    page = pdf_doc[page_idx]
    try:
        page_w = float(page.get_width())
        page_h = float(page.get_height())
        crop_pt = compute_composite_figure_bbox(image_bbox, blocks, page_w, page_h)
        if crop_pt is None:
            return None
        scale = dpi / 72.0
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil()
        sx = pil_img.width / page_w
        sy = pil_img.height / page_h
        px_box = (
            max(0, int(round(crop_pt[0] * sx))),
            max(0, int(round(crop_pt[1] * sy))),
            min(pil_img.width, int(round(crop_pt[2] * sx))),
            min(pil_img.height, int(round(crop_pt[3] * sy))),
        )
        if px_box[2] <= px_box[0] or px_box[3] <= px_box[1]:
            return None
        cropped = pil_img.crop(px_box)
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        return buf.getvalue(), cropped.width, cropped.height
    finally:
        page.close()


def parse_pdf_multimodal(
    pdf_path: Path,
    *,
    course: str,
    relative_path: str,
    assets_root: Path,
    repo_root: Path | None = None,
    year: str = "",
    semester: str = "",
    target_pages: str | None = None,
    ocr_backend: str = "ocria-nano",
    max_chars: int = 1200,
    overlap: int = 150,
    min_image_px: int = 96,
    skip_duplicate_images: bool = True,
    composite_crop: bool = True,
    render_dpi: int = 200,
    parent_store: ParentStore | None = None,
    liteparse_result: Any = None,
) -> dict[str, Any]:
    """Parse a PDF into atomic text, table, and original image+caption parent records.

    If ``parent_store`` is provided, all emitted parent records are upserted into ``db_text``.
    Accepts an optional pre-parsed ``liteparse_result`` for deterministic unit testing.
    """
    rel_norm = relative_path.replace("\\", "/")
    doc_dir = Path(assets_root) / _doc_asset_folder(rel_norm)

    if liteparse_result is None:
        from liteparse import LiteParse

        kwargs: dict[str, Any] = {
            "output_format": "markdown",
            "extract_blocks": True,
            "extract_images": True,
            "ocr_enabled": True,
            "ocr_backend": ocr_backend,
            "quiet": True,
        }
        if target_pages:
            kwargs["target_pages"] = target_pages
        parser = LiteParse(**kwargs)
        liteparse_result = parser.parse(str(pdf_path))

    # Index blocks and markdown by 1-based page number
    page_blocks: dict[int, list[Any]] = {}
    page_markdowns: dict[int, str] = {}
    parents: list[dict[str, Any]] = []
    text_count = 0
    table_count = 0
    image_count = 0
    skipped_decorative = 0

    for idx, page in enumerate(getattr(liteparse_result, "pages", None) or [], 1):
        pnum = int(getattr(page, "page", None)
                   or getattr(page, "page_num", None) or idx)
        md = (getattr(page, "markdown", None) or getattr(
            page, "text", None) or "").strip()
        blocks = list(getattr(page, "blocks", None) or [])
        page_blocks[pnum] = blocks
        page_markdowns[pnum] = md

        segments = split_markdown_atomic(
            md, max_chars=max_chars, overlap=overlap)
        for seg_idx, seg in enumerate(segments):
            atype = seg["asset_type"]
            pid = _make_parent_id(rel_norm, pnum, atype, seg_idx, seg["text"])
            parents.append({
                "chunk_id": pid,
                "parent_id": pid,
                "course": course,
                "year": year,
                "semester": semester,
                "relative_path": rel_norm,
                "unit_type": "page",
                "unit_number": pnum,
                "labels": "",
                "asset_type": atype,
                "asset_path": None,
                "caption": seg["heading"] if atype == "table" else None,
                "text": seg["text"],
            })
            if atype == "table":
                table_count += 1
            else:
                text_count += 1

    # Extract original figures (composited via pypdfium2 when available to preserve vector arrows/notes) + pair captions
    per_page_fig_idx: dict[int, int] = {}
    pdf_doc = None
    if composite_crop and Path(pdf_path).exists():
        try:
            import pypdfium2 as pdfium

            pdf_doc = pdfium.PdfDocument(str(pdf_path))
        except Exception:
            pdf_doc = None

    try:
        for img in getattr(liteparse_result, "images", None) or []:
            if not is_meaningful_figure(
                img,
                min_pixel_dim=min_image_px,
                skip_duplicates=skip_duplicate_images,
            ):
                skipped_decorative += 1
                continue

            pnum = int(getattr(img, "page", 1) or 1)
            fig_idx = per_page_fig_idx.get(pnum, 0) + 1
            per_page_fig_idx[pnum] = fig_idx

            doc_dir.mkdir(parents=True, exist_ok=True)
            rendered = None
            if pdf_doc is not None and getattr(img, "bbox", None) is not None:
                try:
                    rendered = render_composite_figure_png(
                        pdf_doc,
                        pnum,
                        getattr(img, "bbox", None),
                        page_blocks.get(pnum, []),
                        dpi=render_dpi,
                    )
                except Exception:
                    rendered = None

            if rendered is not None:
                png_bytes, out_w, out_h = rendered
                out_file = doc_dir / f"p{pnum}_fig{fig_idx}.png"
                out_file.write_bytes(png_bytes)
                render_mode = "composite_crop"
            else:
                ext = str(getattr(img, "format", "png") or "png").lower().lstrip(".")
                if ext not in ("png", "jpg", "jpeg", "webp"):
                    ext = "png"
                out_file = doc_dir / f"p{pnum}_fig{fig_idx}.{ext}"
                raw_bytes = getattr(img, "bytes", None)
                if raw_bytes:
                    out_file.write_bytes(raw_bytes)
                else:
                    src_path = Path(getattr(img, "path"))
                    out_file.write_bytes(src_path.read_bytes())
                out_w = getattr(img, "width", None)
                out_h = getattr(img, "height", None)
                render_mode = "raw_xobject"

            if repo_root is not None:
                try:
                    stored_asset_path = out_file.resolve().relative_to(
                        Path(repo_root).resolve()).as_posix()
                except ValueError:
                    stored_asset_path = out_file.as_posix()
            else:
                stored_asset_path = out_file.as_posix()

            caption, context = pair_image_caption(
                getattr(img, "bbox", None),
                page_blocks.get(pnum, []),
                page_markdowns.get(pnum, ""),
            )
            figure_text = f"[Figure p.{pnum}] {caption}"
            if context:
                figure_text = f"{figure_text}\n{context}"

            pid = _make_parent_id(rel_norm, pnum, "image", fig_idx, caption)
            parents.append({
                "chunk_id": pid,
                "parent_id": pid,
                "course": course,
                "year": year,
                "semester": semester,
                "relative_path": rel_norm,
                "unit_type": "page",
                "unit_number": pnum,
                "labels": "",
                "asset_type": "image",
                "asset_path": stored_asset_path,
                "caption": caption,
                "text": figure_text,
                "image_width": out_w,
                "image_height": out_h,
                "render_mode": render_mode,
            })
            image_count += 1
    finally:
        if pdf_doc is not None:
            pdf_doc.close()

    if parent_store is not None and parents:
        parent_store.upsert_parents(parents)

    return {
        "relative_path": rel_norm,
        "pages": len(page_markdowns),
        "parents": parents,
        "text_count": text_count,
        "table_count": table_count,
        "image_count": image_count,
        "skipped_decorative_images": skipped_decorative,
    }
