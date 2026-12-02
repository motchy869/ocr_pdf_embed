"""Tests for the OCR document model."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ocr_embed.errors import FormatError
from ocr_embed.models import (
    OcrDocument,
    OcrItem,
    OcrPage,
    load_document,
    save_document,
)


def sample_document() -> OcrDocument:
    """Return a small valid document."""
    return OcrDocument(
        source_pdf="sample.pdf",
        engine="tesseract",
        engine_version="tesseract 5.5.5",
        pages=[
            OcrPage(
                page_index=0,
                image_width=1000,
                image_height=1000,
                items=[OcrItem("確認書", 10, 20, 100, 30, conf=88.5)],
            )
        ],
        metadata={"dpi": 300},
    )


class OcrModelTests(unittest.TestCase):
    """Round-trip and validation tests."""

    def test_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ocr.json"
            document = sample_document()
            save_document(path, document)
            loaded = load_document(path)
            self.assertEqual(loaded.engine, "tesseract")
            self.assertEqual(loaded.pages[0].items[0].text, "確認書")
            self.assertEqual(loaded.metadata["dpi"], 300)
            self.assertEqual(loaded.item_count(), 1)

    def test_non_contiguous_pages_rejected(self) -> None:
        document = OcrDocument(
            source_pdf="sample.pdf",
            engine="tesseract",
            pages=[
                OcrPage(0, 1000, 1000),
                OcrPage(2, 1000, 1000),
            ],
        )
        with self.assertRaises(FormatError):
            document.validate()

    def test_invalid_item_size_rejected(self) -> None:
        with self.assertRaises(FormatError):
            OcrItem.from_dict(
                {"text": "x", "x": 0, "y": 0, "width": 0, "height": 10}
            )

    def test_item_requires_text(self) -> None:
        with self.assertRaises(FormatError):
            OcrItem.from_dict({"x": 0, "y": 0, "width": 10, "height": 10})

    def test_missing_file(self) -> None:
        with self.assertRaises(FormatError):
            load_document(Path("does-not-exist.json"))

    def test_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "broken.json"
            path.write_text("{", encoding="utf-8")
            with self.assertRaises(FormatError):
                load_document(path)

    def test_reserved_metadata_keys_not_overridden(self) -> None:
        document = sample_document()
        document.metadata["engine"] = "should-not-appear"
        data = document.to_dict()
        self.assertEqual(data["engine"], "tesseract")
        self.assertEqual(json.loads(json.dumps(data))["engine"], "tesseract")


if __name__ == "__main__":
    unittest.main()
