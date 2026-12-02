"""Tests for coordinate conversion helpers."""

from __future__ import annotations

import unittest

from ocr_embed.geometry import map_band_items, page_scale
from ocr_embed.models import OcrItem


class GeometryTests(unittest.TestCase):
    """Page scaling and band-to-page mapping."""

    def test_page_scale(self) -> None:
        scale_x, scale_y = page_scale(600.0, 800.0, 1200, 1600)
        self.assertAlmostEqual(scale_x, 0.5)
        self.assertAlmostEqual(scale_y, 0.5)

    def test_page_scale_rejects_zero(self) -> None:
        with self.assertRaises(ValueError):
            page_scale(600.0, 800.0, 0, 100)

    def test_top_band_mapping(self) -> None:
        items = [OcrItem("a", 100, 250, 200, 40)]
        mapped = map_band_items(
            items,
            band_top_pt=0.0,
            band_bottom_pt=400.0,
            core_top_pt=0.0,
            page_height_pt=1000.0,
            band_index=0,
        )
        self.assertEqual(len(mapped), 1)
        self.assertAlmostEqual(mapped[0].y, 100.0)
        self.assertAlmostEqual(mapped[0].height, 16.0)
        self.assertAlmostEqual(mapped[0].x, 100.0)

    def test_lower_band_top_overlap_dropped(self) -> None:
        items = [OcrItem("dup", 100, 0, 200, 40)]
        mapped = map_band_items(
            items,
            band_top_pt=300.0,
            band_bottom_pt=700.0,
            core_top_pt=500.0,
            page_height_pt=1000.0,
            band_index=1,
        )
        self.assertEqual(mapped, [])

    def test_lower_band_core_kept(self) -> None:
        items = [OcrItem("keep", 100, 500, 200, 40)]
        mapped = map_band_items(
            items,
            band_top_pt=300.0,
            band_bottom_pt=700.0,
            core_top_pt=500.0,
            page_height_pt=1000.0,
            band_index=1,
        )
        self.assertEqual(len(mapped), 1)
        self.assertAlmostEqual(mapped[0].y, 500.0)


if __name__ == "__main__":
    unittest.main()
