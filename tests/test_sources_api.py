"""Tests for PDF slide preview rendering (GET /api/sources/preview), multimodal figure
asset serving (GET /api/sources/asset), and multimodal source serialization.
"""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from api.config import Settings
from api.routes_chat import _serialize_source
from api.routes_sources import build_asset_url
from api.server import create_app

_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)
_TINY_JPG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


class SourcesPreviewApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.materials_dir = Path(self.tmp.name) / "materials"
        self.assets_dir = Path(self.tmp.name) / "processed" / "assets"

        pdf_path = self.materials_dir / "Y4S1" / "CS4248" / "12. MT.pdf"
        pdf_path.parent.mkdir(parents=True)
        writer = PdfWriter()
        writer.add_blank_page(width=400, height=300)
        with pdf_path.open("wb") as handle:
            writer.write(handle)
        (self.materials_dir / "notes.txt").write_text("plain text", encoding="utf-8")

        fig_dir = self.assets_dir / "bf9d3d0463d8"
        fig_dir.mkdir(parents=True)
        (fig_dir / "p21_fig1.png").write_bytes(_TINY_PNG)
        (fig_dir / "p18_fig1.jpg").write_bytes(_TINY_JPG)
        (fig_dir / "leak.txt").write_text("do not serve", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _client(self) -> TestClient:
        settings = Settings(
            _env_file=None,
            materials_dir=self.materials_dir,
            assets_dir=self.assets_dir,
            warmup_on_startup=False,
        )
        return TestClient(create_app(settings))

    def test_preview_renders_valid_png_and_enforces_security_bounds(self):
        with self._client() as client:
            ok = client.get("/api/sources/preview", params={"path": "Y4S1/CS4248/12. MT.pdf", "page": 1, "scale": 1.0})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.headers["content-type"], "image/png")
            self.assertTrue(ok.content.startswith(b"\x89PNG\r\n\x1a\n"))

            self.assertEqual(
                client.get("/api/sources/preview", params={"path": "Y4S1/CS4248/12. MT.pdf", "page": 99}).status_code,
                404,
            )
            self.assertEqual(
                client.get("/api/sources/preview", params={"path": "Y4S1/CS4248/missing.pdf", "page": 1}).status_code,
                404,
            )
            self.assertEqual(
                client.get("/api/sources/preview", params={"path": "../../secret.pdf", "page": 1}).status_code,
                400,
            )
            self.assertEqual(
                client.get("/api/sources/preview", params={"path": "notes.txt", "page": 1}).status_code,
                400,
            )

    def test_asset_endpoint_serves_exact_images_and_blocks_traversal(self):
        with self._client() as client:
            # Direct relative path under assets_dir
            png = client.get("/api/sources/asset", params={"path": "bf9d3d0463d8/p21_fig1.png"})
            self.assertEqual(png.status_code, 200)
            self.assertEqual(png.headers["content-type"], "image/png")
            self.assertEqual(png.headers.get("x-content-type-options"), "nosniff")
            self.assertEqual(png.content, _TINY_PNG)

            # Repo-relative processed/assets/... prefix also accepted
            jpg = client.get("/api/sources/asset", params={"path": "processed/assets/bf9d3d0463d8/p18_fig1.jpg"})
            self.assertEqual(jpg.status_code, 200)
            self.assertEqual(jpg.headers["content-type"], "image/jpeg")
            self.assertEqual(jpg.content, _TINY_JPG)

            # Security checks
            self.assertEqual(
                client.get("/api/sources/asset", params={"path": "../../secret.png"}).status_code,
                400,
            )
            self.assertEqual(
                client.get("/api/sources/asset", params={"path": "bf9d3d0463d8/leak.txt"}).status_code,
                400,
            )
            self.assertEqual(
                client.get("/api/sources/asset", params={"path": "bf9d3d0463d8/missing.png"}).status_code,
                404,
            )

    def test_serialize_source_preserves_multimodal_fields_and_asset_url(self):
        img_item = _serialize_source({
            "number": 1,
            "course": "CS2105",
            "relative_path": "Y2S1/CS2105/Lecture Slides/Lec_4&5_Transport_Layer.pdf",
            "unit_type": "page",
            "unit_number": 21,
            "score": 0.89123,
            "text": "[Figure p.21] Reliable Data Transfer: Service Model",
            "asset_type": "image",
            "caption": "Reliable Data Transfer: Service Model",
            "asset_path": "processed/assets/bf9d3d0463d8/p21_fig1.png",
        })
        self.assertEqual(img_item.asset_type, "image")
        self.assertEqual(img_item.caption, "Reliable Data Transfer: Service Model")
        self.assertEqual(img_item.asset_url, "/api/sources/asset?path=bf9d3d0463d8/p21_fig1.png")

        table_item = _serialize_source({
            "number": 2,
            "course": "CS2100",
            "relative_path": "Y1S2/CS2100/Lect22.pdf",
            "unit_type": "page",
            "unit_number": 28,
            "score": 0.81,
            "text": "| Valid | Tag |\n| --- | --- |",
            "asset_type": "table",
            "caption": "Direct Mapped Cache Structure",
        })
        self.assertEqual(table_item.asset_type, "table")
        self.assertEqual(table_item.caption, "Direct Mapped Cache Structure")
        self.assertIsNone(table_item.asset_url)

        # Plain text source stays backward compatible
        text_item = _serialize_source({
            "number": 3,
            "course": "CS2040C",
            "relative_path": "Y2S1/CS2040C/L03a.pdf",
            "text": "Big O definition",
        })
        self.assertEqual(text_item.asset_type, "text")
        self.assertIsNone(text_item.caption)
        self.assertIsNone(text_item.asset_url)
        self.assertIsNone(build_asset_url(None))


if __name__ == "__main__":
    unittest.main()
