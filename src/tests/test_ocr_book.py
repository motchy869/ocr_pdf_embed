"""Tests for the chunked OCR helper script."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ocr_embed.models import OcrItem
from scripts.ocr_book import _drop_contained_prefix_items, _empty_page_indices


class OcrBookTests(unittest.TestCase):
    """Test helpers used by ``scripts/ocr_book.py``."""

    def test_drop_contained_prefix_duplicate(self) -> None:
        full = OcrItem(
            "後の各プレーヤーの位置を示している。列Cはまた、速度ベクトルを"
            "決定し、艦艇あるいはチャフ雲がまだ分解能セル内にあるかどうかを"
            "判断する。",
            88,
            746,
            818,
            156,
        )
        first_line = OcrItem(
            "後の各プレーヤーの位置を示している。列 C はまた、速度ベクトルを"
            "決定 し、",
            88,
            746,
            811,
            16,
        )
        table_one = OcrItem("1", 555, 382, 158, 14)
        table_value = OcrItem("1.001511188", 555, 368, 158, 14)

        kept = _drop_contained_prefix_items(
            [full, first_line, table_one, table_value]
        )

        self.assertEqual(len(kept), 3)
        self.assertIn(full, kept)
        self.assertNotIn(first_line, kept)
        self.assertIn(table_one, kept)

    def test_empty_page_indices(self) -> None:
        payload = {
            "pages": [
                {"text": "ok", "finish_reason": "stop"},
                {"text": "", "finish_reason": "stop"},
                {"text": "   ", "finish_reason": "stop"},
                {"finish_reason": "stop"},
                {"text": "tail", "finish_reason": "length"},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "response.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(_empty_page_indices(path), [1, 2, 3])
            self.assertEqual(_empty_page_indices(Path(tmp) / "none.json"), [])


if __name__ == "__main__":
    unittest.main()
