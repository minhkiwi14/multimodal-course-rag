import tempfile
import unittest
import zipfile
from pathlib import Path

from pypdf import PdfWriter

from extract_materials import extract_file, safe_source


class ExtractionTests(unittest.TestCase):
    def test_pdf_pages_and_empty_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blank.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=72, height=72)
            writer.write(path)
            self.assertEqual(list(extract_file(path)), [("page", 1, "", None)])

    def test_pptx_uses_presentation_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slides.pptx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("ppt/presentation.xml", '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><p:sldIdLst><p:sldId r:id="r2"/><p:sldId r:id="r1"/></p:sldIdLst></p:presentation>')
                archive.writestr("ppt/_rels/presentation.xml.rels", '<Relationships><Relationship Id="r1" Target="slides/slide1.xml"/><Relationship Id="r2" Target="slides/slide2.xml"/></Relationships>')
                for number in (1, 2):
                    archive.writestr(f"ppt/slides/slide{number}.xml", f'<a:p xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:r><a:t>Slide {number}</a:t></a:r></a:p>')
            self.assertEqual(list(extract_file(path)), [("slide", 1, "Slide 2", None), ("slide", 2, "Slide 1", None)])

    def test_docx_and_text_have_no_invented_page_number(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "doc.docx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>')
            self.assertEqual(list(extract_file(path)), [("document", None, "Hello", None)])
            path = Path(directory) / "notes.txt"
            path.write_text("Notes", encoding="utf-8")
            self.assertEqual(list(extract_file(path)), [("document", None, "Notes", None)])

    def test_invalid_sources_and_legacy_format(self):
        with self.assertRaises(ValueError):
            safe_source("../outside.pdf")
        with self.assertRaises(ValueError):
            list(extract_file(Path("old.doc")))


if __name__ == "__main__":
    unittest.main()
