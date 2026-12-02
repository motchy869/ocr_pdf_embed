"""Smoke test for the invisible text embedding stage."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pymupdf

from ocr_embed.embedding import embed_document
from ocr_embed.errors import EmbedError
from ocr_embed.models import OcrDocument, OcrItem, OcrPage


class EmbeddingTests(unittest.TestCase):
    """Embed a CJK span and verify appearance and searchability."""

    def test_embed_invisible_and_searchable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.pdf"
            output = Path(temp_dir) / "output.pdf"

            doc = pymupdf.open()
            page = doc.new_page(width=300, height=300)
            page.insert_text((20, 40), "visible", fontsize=12)
            doc.save(str(source))
            doc.close()

            document = OcrDocument(
                source_pdf=str(source),
                engine="test",
                pages=[
                    OcrPage(
                        page_index=0,
                        image_width=1000,
                        image_height=1000,
                        items=[OcrItem("テストABC", 100, 100, 500, 50)],
                    )
                ],
            )
            stats = embed_document(source, document, output)
            self.assertEqual(stats.items_inserted, 1)
            self.assertEqual(stats.chars_inserted, len("テストABC"))

            with pymupdf.open(source) as src_doc, pymupdf.open(output) as out_doc:
                before = src_doc[0].get_pixmap(dpi=72).samples
                after = out_doc[0].get_pixmap(dpi=72).samples
                self.assertEqual(before, after)
                text = out_doc[0].get_text("text")
                self.assertIn("テスト", text)
                hits = out_doc[0].search_for(
                    "テスト", flags=pymupdf.TEXTFLAGS_TEXT
                )
                self.assertGreaterEqual(len(hits), 1)

    def test_page_count_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.pdf"
            doc = pymupdf.open()
            doc.new_page(width=100, height=100)
            doc.new_page(width=100, height=100)
            doc.save(str(source))
            doc.close()
            document = OcrDocument(
                source_pdf=str(source),
                engine="test",
                pages=[OcrPage(0, 1000, 1000, [OcrItem("x", 0, 0, 10, 10)])],
            )
            with self.assertRaises(EmbedError):
                embed_document(source, document, Path(temp_dir) / "out.pdf")


if __name__ == "__main__":
    unittest.main()
