"""Tests for pipeline orchestration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pymupdf

from ocr_embed.errors import ConfigurationError
from ocr_embed.models import OcrDocument, OcrItem, OcrPage, load_document
from ocr_embed.pipeline import default_json_path, default_output_pdf, run_embed, run_extract


class FakeEngine:
    """Engine stub that returns a fixed document."""

    name = "fake"

    def __init__(self, document: OcrDocument) -> None:
        self.document = document

    def extract(self, input_pdf: Path, pages_dir: Path) -> OcrDocument:
        del input_pdf, pages_dir  # The stub returns a fixed document.
        return self.document


def make_pdf(path: Path, pages: int = 1) -> None:
    """Create a small PDF with the given number of pages."""
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=200, height=200)
    doc.save(str(path))
    doc.close()


def make_document(source: Path) -> OcrDocument:
    """Create a one-page OCR document."""
    return OcrDocument(
        source_pdf=str(source),
        engine="fake",
        pages=[
            OcrPage(
                page_index=0,
                image_width=1000,
                image_height=1000,
                items=[OcrItem("テスト", 100, 100, 300, 50)],
            )
        ],
    )


class PipelineTests(unittest.TestCase):
    """Extract/embed orchestration and overwrite protection."""

    def test_run_extract_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            source = base / "input.pdf"
            make_pdf(source)
            json_path = base / "ocr.json"
            document = make_document(source)
            result = run_extract(
                source, json_path, FakeEngine(document), base / "pages"
            )
            self.assertEqual(result.item_count(), 1)
            self.assertTrue(json_path.is_file())
            self.assertEqual(load_document(json_path).engine, "fake")

    def test_run_embed_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            source = base / "input.pdf"
            make_pdf(source)
            json_path = base / "ocr.json"
            run_extract(source, json_path, FakeEngine(make_document(source)), base / "pages")
            output = base / "out.pdf"
            run_embed(source, json_path, output)
            self.assertTrue(output.is_file())
            with self.assertRaises(ConfigurationError):
                run_embed(source, json_path, output)
            run_embed(source, json_path, output, force=True)

    def test_default_paths(self) -> None:
        input_pdf = Path("sample.pdf")
        self.assertEqual(
            default_json_path(input_pdf, Path("work")), Path("work/sample.ocr.json")
        )
        self.assertEqual(
            default_output_pdf(input_pdf, Path("out"), False),
            Path("out/sample_searchable.pdf"),
        )
        self.assertEqual(
            default_output_pdf(input_pdf, Path("out"), True),
            Path("out/sample_debug.pdf"),
        )


if __name__ == "__main__":
    unittest.main()
