"""Tests for the DeepSeek OCR response parser."""

from __future__ import annotations

import unittest
from pathlib import Path

from ocr_embed.engines.deepseek import response_to_document
from ocr_embed.errors import EngineError


class ResponseToDocumentTests(unittest.TestCase):
    """Test conversion of raw API payloads into OCR documents."""

    def test_truncated_page_without_spans_returns_empty_page(self) -> None:
        payload = {
            "pages": [
                {"index": 0, "text": "", "finish_reason": "length"},
            ]
        }

        document = response_to_document(
            payload, Path("input.pdf"), "rich_layout_recognition"
        )

        self.assertEqual(len(document.pages), 1)
        self.assertEqual(document.pages[0].items, [])

    def test_empty_response_page_returns_empty_page(self) -> None:
        payload = {
            "pages": [
                {"index": 0, "text": "", "finish_reason": "stop"},
            ]
        }

        document = response_to_document(
            payload, Path("input.pdf"), "rich_layout_recognition"
        )

        self.assertEqual(len(document.pages), 1)
        self.assertEqual(document.pages[0].items, [])

    def test_text_without_spans_still_raises(self) -> None:
        payload = {
            "pages": [
                {
                    "index": 0,
                    "text": "plain text without spans",
                    "finish_reason": "stop",
                },
            ]
        }

        with self.assertRaises(EngineError):
            response_to_document(
                payload, Path("input.pdf"), "rich_layout_recognition"
            )


if __name__ == "__main__":
    unittest.main()
