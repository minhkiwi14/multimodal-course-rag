"""Unit and integration tests for Step 3B multimodal parser (src/multimodal_parser.py)."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from multimodal_parser import (
    compute_composite_figure_bbox,
    is_meaningful_figure,
    pair_image_caption,
    parse_pdf_multimodal,
    split_markdown_atomic,
)
from multivector import build_child_representations
from parent_store import ParentStore

# Minimal valid 1x1 PNG bytes for lossless image recovery verification
_FAKE_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


class MultimodalParserTests(unittest.TestCase):
    def test_split_markdown_atomic_keeps_large_table_intact_with_heading(self) -> None:
        rows = "\n".join(
            f"| Row {i} | TCP behavior detail number {i} | UDP behavior detail number {i} |" for i in range(1, 25))
        md = (
            "## Transport Protocols\n\n"
            "Introductory prose explaining transport layer multiplexing.\n\n"
            "| Metric | TCP | UDP |\n"
            "| --- | --- | --- |\n"
            f"{rows}\n\n"
            "Closing prose summarizing when to choose UDP over TCP."
        )
        segments = split_markdown_atomic(md, max_chars=400, overlap=50)
        tables = [s for s in segments if s["asset_type"] == "table"]
        texts = [s for s in segments if s["asset_type"] == "text"]

        self.assertEqual(
            len(tables), 1, "Table must stay atomic even when larger than max_chars")
        self.assertIn("## Transport Protocols", tables[0]["text"])
        self.assertIn("Row 1", tables[0]["text"])
        self.assertIn("Row 24", tables[0]["text"])
        self.assertGreaterEqual(len(texts), 2)

    def test_pair_image_caption_prefers_nearest_explicit_caption_then_slide_heading(self) -> None:
        img_bbox = SimpleNamespace(
            x=50.0, y=100.0, width=300.0, height=200.0)  # bottom = 300
        blocks = [
            SimpleNamespace(kind="page_header", text="CS2105 Lecture 4",
                            bbox=SimpleNamespace(x=10, y=5, width=200, height=12)),
            SimpleNamespace(kind="heading", text="TCP 3-Way Handshake",
                            bbox=SimpleNamespace(x=40, y=40, width=300, height=24)),
            SimpleNamespace(kind="paragraph", text="Figure 2: SYN, SYN-ACK, ACK sequence diagram.",
                            bbox=SimpleNamespace(x=50, y=310, width=300, height=18)),
            SimpleNamespace(kind="paragraph", text="Figure 9: Unrelated diagram far below.",
                            bbox=SimpleNamespace(x=50, y=650, width=300, height=18)),
        ]
        caption, _ctx = pair_image_caption(img_bbox, blocks)
        self.assertEqual(
            caption, "Figure 2: SYN, SYN-ACK, ACK sequence diagram.")

        # Slide without explicit "Figure N:" caption falls back to heading + nearest body text
        slide_blocks = [
            SimpleNamespace(kind="page_header", text="CS2100 Lecture 22",
                            bbox=SimpleNamespace(x=10, y=5, width=200, height=12)),
            SimpleNamespace(kind="heading", text="Direct Mapped Cache Structure",
                            bbox=SimpleNamespace(x=40, y=40, width=300, height=24)),
            SimpleNamespace(kind="paragraph", text="Each cache line stores a valid bit, tag, and data block.",
                            bbox=SimpleNamespace(x=50, y=320, width=300, height=18)),
        ]
        caption2, ctx2 = pair_image_caption(img_bbox, slide_blocks)
        self.assertEqual(caption2, "Direct Mapped Cache Structure")
        self.assertIn("valid bit", ctx2)

    def test_is_meaningful_figure_filters_tiny_icons_and_duplicates(self) -> None:
        good_fig = SimpleNamespace(width=640, height=400, bbox=SimpleNamespace(
            width=300, height=200), duplicate_of=None, bytes=_FAKE_PNG_BYTES, path=None)
        tiny_icon = SimpleNamespace(width=32, height=32, bbox=SimpleNamespace(
            width=20, height=20), duplicate_of=None, bytes=_FAKE_PNG_BYTES, path=None)
        dup_logo = SimpleNamespace(width=512, height=512, bbox=SimpleNamespace(
            width=64, height=64), duplicate_of="p1_1", bytes=_FAKE_PNG_BYTES, path=None)

        self.assertTrue(is_meaningful_figure(good_fig))
        self.assertFalse(is_meaningful_figure(tiny_icon))
        self.assertFalse(is_meaningful_figure(dup_logo))

    def test_parse_pdf_multimodal_saves_lossless_png_and_roundtrips_parent_store_and_multivector(self) -> None:
        fake_page = SimpleNamespace(
            page=28,
            markdown=(
                "## Cache Structure\n\n"
                "| Bit | Meaning |\n"
                "| --- | --- |\n"
                "| Valid | Indicates valid cache line |\n\n"
                "The tag field identifies the upper address bits."
            ),
            blocks=[
                SimpleNamespace(kind="heading", text="Cache Structure", bbox=SimpleNamespace(
                    x=40, y=40, width=300, height=20)),
                SimpleNamespace(kind="caption", text="Figure 4.1: Direct-mapped cache lookup.",
                                bbox=SimpleNamespace(x=50, y=310, width=300, height=16)),
            ],
        )
        fake_result = SimpleNamespace(
            pages=[fake_page],
            images=[
                SimpleNamespace(page=28, width=500, height=300, bbox=SimpleNamespace(
                    x=50, y=100, width=300, height=200), duplicate_of=None, format="png", bytes=_FAKE_PNG_BYTES, path=None),
                SimpleNamespace(page=28, width=24, height=24, bbox=SimpleNamespace(
                    x=0, y=0, width=20, height=20), duplicate_of=None, format="png", bytes=_FAKE_PNG_BYTES, path=None),
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets_dir = root / "processed" / "assets"
            with ParentStore(root / "parents.sqlite") as store:
                out = parse_pdf_multimodal(
                    root / "dummy.pdf",
                    course="CS2100",
                    relative_path="Y1S2/CS2100/Lect22.pdf",
                    assets_root=assets_dir,
                    repo_root=root,
                    parent_store=store,
                    liteparse_result=fake_result,
                )
                self.assertEqual(out["table_count"], 1)
                self.assertEqual(out["text_count"], 1)
                self.assertEqual(out["image_count"], 1)
                self.assertEqual(out["skipped_decorative_images"], 1)
                self.assertEqual(store.count(), 3)

                img_parent = next(
                    p for p in out["parents"] if p["asset_type"] == "image")
                saved_png = root / img_parent["asset_path"]
                self.assertTrue(saved_png.exists())
                self.assertEqual(saved_png.read_bytes(), _FAKE_PNG_BYTES)
                self.assertEqual(
                    img_parent["caption"], "Figure 4.1: Direct-mapped cache lookup.")

                hydrated = store.get_parents([img_parent["parent_id"]])[
                    img_parent["parent_id"]]
                self.assertEqual(hydrated["asset_type"], "image")
                self.assertEqual(hydrated["asset_path"],
                                 img_parent["asset_path"])
                self.assertEqual(
                    hydrated["caption"], "Figure 4.1: Direct-mapped cache lookup.")

                children = build_child_representations(
                    hydrated, use_contextual_header=False)
                rep_types = {ch["rep_type"] for ch in children}
                self.assertIn("caption", rep_types)
                self.assertTrue(
                    all(ch["parent_id"] == img_parent["parent_id"] for ch in children))

    def test_compute_composite_figure_bbox_expands_for_nearby_callouts_but_excludes_header(self) -> None:
        img_bbox = SimpleNamespace(x=61.5, y=106.7, width=555.0, height=384.7)
        blocks = [
            SimpleNamespace(kind="page_header", text="CS2105", bbox=SimpleNamespace(
                x=14.0, y=11.0, width=64.0, height=20.0)),
            SimpleNamespace(kind="heading", text="Reliable Data Transfer", bbox=SimpleNamespace(
                x=49.0, y=35.0, width=600.0, height=53.0)),
            SimpleNamespace(kind="paragraph", text="transfer packet", bbox=SimpleNamespace(
                x=32.5, y=358.5, width=118.7, height=61.0)),
            SimpleNamespace(kind="paragraph", text="receive packet", bbox=SimpleNamespace(
                x=568.4, y=421.8, width=109.0, height=41.8)),
        ]
        crop = compute_composite_figure_bbox(
            img_bbox, blocks, page_width=720.0, page_height=540.0, padding_pt=10.0)
        self.assertIsNotNone(crop)
        x0, y0, x1, y1 = crop
        self.assertLessEqual(
            x0, 23.0, "Must expand left to include 'transfer packet' callout")
        self.assertGreaterEqual(
            x1, 687.0, "Must expand right to include 'receive packet' callout")
        self.assertGreaterEqual(
            y0, 95.0, "Must not include the slide header/title above y=88")

    def test_retrieval_keeps_image_asset_alongside_near_duplicate_text_chunk(self) -> None:
        from retrieval_strategy import search

        class _Vec(list):
            def tolist(self):
                return list(self)

        class _FakeEmbedder:
            def query_embed(self, _query):
                yield _Vec([1.0, 0.0])

        class _FakeClient:
            def query_points(self, **_kwargs):
                return SimpleNamespace(points=[
                    SimpleNamespace(
                        id="txt-21",
                        score=0.84,
                        payload={
                            "course": "CS2105",
                            "relative_path": "Y2S1/CS2105/Lec_4&5.pdf",
                            "unit_type": "page",
                            "unit_number": 21,
                            "asset_type": "text",
                            "text": "Reliable Data Transfer: Service Model receive packet from channel",
                        },
                    ),
                    SimpleNamespace(
                        id="img-21",
                        score=0.82,
                        payload={
                            "course": "CS2105",
                            "relative_path": "Y2S1/CS2105/Lec_4&5.pdf",
                            "unit_type": "page",
                            "unit_number": 21,
                            "asset_type": "image",
                            "asset_path": "processed/assets/bf9d3d0463d8/p21_fig1.png",
                            "caption": "Reliable Data Transfer: Service Model",
                            "text": "[Figure p.21] Reliable Data Transfer: Service Model receive packet from channel",
                        },
                    ),
                ])

        hits = search(_FakeClient(), _FakeEmbedder(), "Reliable Data Transfer service model", "CS2105", limit=5)
        asset_types = [h.get("asset_type") for h in hits]
        self.assertIn("text", asset_types)
        self.assertIn("image", asset_types)


if __name__ == "__main__":
    unittest.main()
