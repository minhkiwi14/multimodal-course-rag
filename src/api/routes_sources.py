"""Safe serving of original PDF slide previews and extracted multimodal figure assets."""

import io
import logging
from pathlib import Path
from urllib.parse import quote

import pypdfium2 as pdfium
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from starlette.concurrency import run_in_threadpool

from api.config import Settings
from api.dependencies import get_settings_dep
from api.schemas import ErrorResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/sources", tags=["sources"])

_ALLOWED_ASSET_MEDIA_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def build_asset_url(asset_path: str | None) -> str | None:
    """Build a safe ``/api/sources/asset`` URL for a stored relative multimodal asset path."""
    cleaned = (asset_path or "").replace("\\", "/").strip().lstrip("/")
    if not cleaned:
        return None
    if cleaned.startswith("processed/assets/"):
        cleaned = cleaned[len("processed/assets/"):]
    return f"/api/sources/asset?path={quote(cleaned, safe='/')}"


def _resolve_asset_path(assets_dir: Path, relative_path: str) -> tuple[Path, str]:
    """Resolve an image asset path strictly inside ``assets_dir``, blocking traversal & symlinks."""
    normalized = (relative_path or "").replace("\\", "/").strip().lstrip("/")
    if normalized.startswith("processed/assets/"):
        normalized = normalized[len("processed/assets/"):]
    rel = Path(normalized)
    if not normalized or rel.is_absolute() or ".." in rel.parts:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid asset path")

    media_type = _ALLOWED_ASSET_MEDIA_TYPES.get(rel.suffix.lower())
    if media_type is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PNG, JPEG, and WebP figure assets are supported",
        )

    root = assets_dir.resolve()
    full = (assets_dir / rel).resolve()
    if not full.is_relative_to(root):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Asset path resolves outside assets directory")
    if not full.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Asset not found: {normalized}")
    return full, media_type


def _resolve_pdf_path(materials_dir: Path, relative_path: str) -> Path:
    """Resolve a relative PDF path strictly inside ``materials_dir``, blocking traversal & symlinks."""
    normalized = (relative_path or "").replace("\\", "/").strip().lstrip("/")
    rel = Path(normalized)
    if not normalized or rel.is_absolute() or ".." in rel.parts:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid relative file path")
    if rel.suffix.lower() != ".pdf":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only PDF files support page preview")

    root = materials_dir.resolve()
    full = (materials_dir / rel).resolve()
    if not full.is_relative_to(root):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Path resolves outside materials directory")
    if not full.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"PDF file not found: {normalized}")
    return full


def _render_pdf_page_png(pdf_path: Path, page: int, scale: float) -> bytes:
    """Render a 1-based PDF page to PNG bytes using pypdfium2."""
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        total_pages = len(doc)
        if page < 1 or page > total_pages:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Page {page} out of range (1–{total_pages})",
            )
        pdf_page = doc[page - 1]
        try:
            bitmap = pdf_page.render(scale=scale)
            pil_image = bitmap.to_pil()
            buf = io.BytesIO()
            pil_image.save(buf, format="PNG")
            return buf.getvalue()
        finally:
            pdf_page.close()
    finally:
        doc.close()


@router.get(
    "/preview",
    summary="Render a 1-based PDF page from course materials as PNG",
    responses={
        200: {"content": {"image/png": {}}},
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
    },
)
async def preview_pdf_page(
    path: str = Query(..., description="Relative path under materials/ (e.g. Y4S1/CS4248/Lecture slides/12. MT.pdf)"),
    page: int = Query(..., ge=1, description="1-based page number"),
    scale: float = Query(default=2.0, ge=0.5, le=3.0, description="Render zoom factor (2.0 ≈ 144 DPI)"),
    settings: Settings = Depends(get_settings_dep),
) -> Response:
    pdf_path = _resolve_pdf_path(settings.materials_dir, path)
    png_bytes = await run_in_threadpool(_render_pdf_page_png, pdf_path, page, scale)
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get(
    "/asset",
    summary="Serve an extracted original/composited figure asset (PNG/JPEG/WebP)",
    responses={
        200: {"content": {"image/png": {}, "image/jpeg": {}, "image/webp": {}}},
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
    },
)
async def get_figure_asset(
    path: str = Query(..., description="Relative asset path under processed/assets/ (e.g. bf9d3d0463d8/p21_fig1.png)"),
    settings: Settings = Depends(get_settings_dep),
) -> Response:
    asset_file, media_type = _resolve_asset_path(settings.assets_dir, path)
    data = await run_in_threadpool(asset_file.read_bytes)
    return Response(
        content=data,
        media_type=media_type,
        headers={
            "Cache-Control": "private, max-age=86400",
            "X-Content-Type-Options": "nosniff",
        },
    )
