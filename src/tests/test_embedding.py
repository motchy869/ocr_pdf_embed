"""Smoke test for the invisible text embedding stage."""

from __future__ import annotations

import tempfile
import unicodedata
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

    def test_multiline_block_is_reflowed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.pdf"
            output = Path(temp_dir) / "output.pdf"

            doc = pymupdf.open()
            doc.new_page(width=300, height=400)
            doc.save(str(source))
            doc.close()

            text = (
                "本書は、その源となった毎月連載の入門記事と同様に、電子戦 "
                "(electronic warfare; EW) という広範で、重要かつ興味深い分野の"
                "トップレベルの見方を提供することを目的としている。"
            ) * 2
            document = OcrDocument(
                source_pdf=str(source),
                engine="test",
                pages=[
                    OcrPage(
                        page_index=0,
                        image_width=1000,
                        image_height=1000,
                        items=[OcrItem(text, 100, 100, 800, 300)],
                    )
                ],
            )
            stats = embed_document(source, document, output)
            self.assertEqual(stats.items_inserted, 1)
            self.assertEqual(stats.chars_inserted, len(text))

            with pymupdf.open(output) as out_doc:
                page = out_doc[0]
                spans = [
                    span
                    for block in page.get_text("dict")["blocks"]
                    for line in block.get("lines", [])
                    for span in line["spans"]
                ]
                self.assertGreater(len(spans), 1)
                origins = {round(span["origin"][1], 2) for span in spans}
                self.assertGreater(len(origins), 1)
                # The font must be small enough to wrap inside the 120 pt box.
                self.assertLess(spans[0]["size"], 120.0)
                for span in spans:
                    self.assertGreaterEqual(span["bbox"][0], 30.0 - 1.0)
                    self.assertLessEqual(span["bbox"][2], 270.0 + 1.0)
                    self.assertGreaterEqual(span["origin"][1], 40.0 - 1.0)
                    self.assertLessEqual(span["origin"][1], 160.0 + 1.0)
                extracted = unicodedata.normalize(
                    "NFKC", "".join(page.get_text("text").split())
                )
                expected = unicodedata.normalize("NFKC", "".join(text.split()))
                self.assertEqual(extracted, expected)

    def test_compatibility_ideographs_extract_canonically(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.pdf"
            output = Path(temp_dir) / "output.pdf"

            doc = pymupdf.open()
            doc.new_page(width=300, height=200)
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
                        items=[
                            OcrItem("序論 見方 資料 完了", 100, 200, 800, 100)
                        ],
                    )
                ],
            )
            embed_document(source, document, output)
            with pymupdf.open(output) as out_doc:
                text = out_doc[0].get_text("text")
                for term in ("序論", "見方", "資料", "完了"):
                    self.assertIn(term, text)
                    self.assertGreaterEqual(
                        len(out_doc[0].search_for(term)), 1
                    )

    def test_fullwidth_punctuation_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.pdf"
            output = Path(temp_dir) / "output.pdf"

            doc = pymupdf.open()
            doc.new_page(width=400, height=200)
            doc.save(str(source))
            doc.close()

            text = "り除き，三角測量"
            document = OcrDocument(
                source_pdf=str(source),
                engine="test",
                pages=[
                    OcrPage(
                        page_index=0,
                        image_width=1000,
                        image_height=1000,
                        items=[OcrItem(text, 50, 400, 900, 100)],
                    )
                ],
            )
            embed_document(source, document, output)
            with pymupdf.open(output) as out_doc:
                extracted = out_doc[0].get_text("text").strip()
                self.assertIn(text, extracted)
                self.assertGreaterEqual(
                    len(out_doc[0].search_for(text)), 1
                )

    def test_subscript_digits_are_embedded_as_ascii(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.pdf"
            output = Path(temp_dir) / "output.pdf"

            doc = pymupdf.open()
            doc.new_page(width=300, height=200)
            doc.save(str(source))
            doc.close()

            text = "C₁に加わる電圧"
            document = OcrDocument(
                source_pdf=str(source),
                engine="test",
                pages=[
                    OcrPage(
                        page_index=0,
                        image_width=1000,
                        image_height=1000,
                        items=[OcrItem(text, 100, 200, 800, 100)],
                    )
                ],
            )
            embed_document(source, document, output)
            with pymupdf.open(output) as out_doc:
                extracted = out_doc[0].get_text("text").strip()
                self.assertIn("C1に加わる電圧", extracted)
                self.assertGreaterEqual(
                    len(out_doc[0].search_for("C1に加わる")), 1
                )

    def test_superscript_signs_are_embedded_as_ascii(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.pdf"
            output = Path(temp_dir) / "output.pdf"

            doc = pymupdf.open()
            doc.new_page(width=300, height=200)
            doc.save(str(source))
            doc.close()

            text = "s⁻²・vₓ・kg"
            document = OcrDocument(
                source_pdf=str(source),
                engine="test",
                pages=[
                    OcrPage(
                        page_index=0,
                        image_width=1000,
                        image_height=1000,
                        items=[OcrItem(text, 100, 200, 800, 100)],
                    )
                ],
            )
            embed_document(source, document, output)
            with pymupdf.open(output) as out_doc:
                extracted = out_doc[0].get_text("text").strip()
                self.assertIn("s-2", extracted)
                self.assertIn("vx", extracted)
                self.assertNotIn("\x00", extracted)
                self.assertGreaterEqual(len(out_doc[0].search_for("s-2")), 1)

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
