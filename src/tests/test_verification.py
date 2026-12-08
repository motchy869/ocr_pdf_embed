"""Tests for verification fallbacks."""

from __future__ import annotations

import unittest

import pymupdf

from ocr_embed.verification import search_hits


class VerificationTests(unittest.TestCase):
    """Test the normalized-text search fallback."""

    def test_search_hits_falls_back_to_normalized_text(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=200, height=200)
        page.insert_text((50, 50), "無", fontsize=12, fontname="japan")
        page.insert_text((50, 70), "線", fontsize=12, fontname="japan")

        self.assertEqual(len(page.search_for("無線")), 0)
        self.assertGreaterEqual(search_hits(page, "無線"), 1)
        doc.close()

    def test_search_hits_normalizes_superscript_minus(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=200, height=200)
        page.insert_text((20, 50), "m-2 kg", fontsize=12)

        self.assertGreaterEqual(search_hits(page, "m⁻² kg"), 1)
        doc.close()


if __name__ == "__main__":
    unittest.main()
