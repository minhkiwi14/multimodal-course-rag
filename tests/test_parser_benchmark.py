"""Unit tests for Step 3A multimodal parser comparison module (src/parser_benchmark.py)."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pypdf import PdfWriter

from parser_benchmark import (
    ParserRunResult,
    aggregate_parser_results,
    count_caption_mentions,
    count_corrupted_glyphs,
    count_markdown_tables,
    format_target_pages,
    parse_with_docling,
    parse_with_pypdf,
)


class ParserBenchmarkUnitTests(unittest.TestCase):
    def test_metric_helpers_count_tables_glyphs_and_captions(self) -> None:
        sample = (
            "## TCP vs UDP\n\n"
            "| Feature | TCP | UDP |\n"
            "| --- | --- | --- |\n"
            "| Reliable | Yes | No |\n\n"
            "Figure 1: Three-way handshake diagram.\n"
            "Broken symbol: \ufffd and private glyph \ue012.\n"
        )
        self.assertEqual(count_markdown_tables(sample), 1)
        self.assertEqual(count_corrupted_glyphs(sample), 2)
        self.assertEqual(count_caption_mentions(sample), 1)
        self.assertEqual(format_target_pages([5, 2, 5, 1]), "1,2,5")

    def test_parse_with_pypdf_handles_missing_file_gracefully(self) -> None:
        res = parse_with_pypdf(Path("nonexistent_file_xyz.pdf"), [1, 2])
        self.assertIsNotNone(res.error)
        self.assertEqual(res.pages_parsed, 0)
        self.assertEqual(res.pages_per_second, 0.0)

    def test_parse_with_pypdf_on_blank_synthetic_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "blank.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=612, height=792)
            writer.add_blank_page(width=612, height=792)
            with pdf.open("wb") as handle:
                writer.write(handle)

            res = parse_with_pypdf(pdf, [1, 2])
            self.assertIsNone(res.error)
            self.assertEqual(res.pages_parsed, 2)
            self.assertEqual(res.non_empty_pages, 0)

    def test_parse_with_docling_adapter_extracts_tables_pictures_and_captions(self) -> None:
        class _FakePicture:
            def __init__(self, page_no: int, caption: str) -> None:
                self.prov = [SimpleNamespace(page_no=page_no)]
                self._caption = caption

            def caption_text(self, _doc) -> str:
                return self._caption

            def get_image(self, _doc):
                return None

        class _FakeDoc:
            tables = [SimpleNamespace(prov=[SimpleNamespace(page_no=1)])]
            pictures = [
                _FakePicture(1, "Figure 1: Cache mapping diagram"),
                _FakePicture(2, ""),
                _FakePicture(9, "Figure 9: Out of requested page range"),
            ]

            def export_to_markdown(self, page_no: int | None = None) -> str:
                if page_no == 1:
                    return "## Cache\n| Bit | Meaning |\n| --- | --- |\n| V | Valid |"
                if page_no == 2:
                    return "Direct-mapped cache uses index bits to select one cache line."
                return ""

        class _FakeConverter:
            def convert(self, _path: str, page_range=None):
                self.page_range = page_range
                return SimpleNamespace(document=_FakeDoc())

        conv = _FakeConverter()
        res = parse_with_docling(Path("sample.pdf"), [1, 2], converter=conv)
        self.assertIsNone(res.error)
        self.assertEqual(conv.page_range, (1, 2))
        self.assertEqual(res.pages_parsed, 2)
        self.assertEqual(res.non_empty_pages, 2)
        self.assertEqual(res.table_count, 1)
        self.assertEqual(res.image_count, 2)
        self.assertEqual(res.paired_caption_count, 1)

    def test_aggregate_parser_results_computes_retention_and_throughput(self) -> None:
        rows = [
            ParserRunResult("docling", "a.pdf", [1, 2], 2, 2, 4.0, 0.5, 500, 0, 2, 3, 2),
            ParserRunResult("docling", "b.pdf", [1, 2], 2, 1, 1.0, 2.0, 250, 1, 1, 1, 1),
        ]
        agg = aggregate_parser_results(rows)
        self.assertEqual(agg["docling"]["pages_parsed"], 4)
        self.assertEqual(agg["docling"]["non_empty_pages"], 3)
        self.assertAlmostEqual(agg["docling"]["page_retention_rate"], 0.75)
        self.assertAlmostEqual(agg["docling"]["pages_per_second"], 0.8)
        self.assertEqual(agg["docling"]["table_count"], 3)
        self.assertEqual(agg["docling"]["image_count"], 4)
        self.assertEqual(agg["docling"]["paired_caption_count"], 3)


if __name__ == "__main__":
    unittest.main()
