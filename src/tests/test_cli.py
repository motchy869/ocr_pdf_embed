"""CLI parsing tests."""

from __future__ import annotations

import contextlib
import io
import unittest
from pathlib import Path

from ocr_embed.cli import build_parser, command_verify


class CliTests(unittest.TestCase):
    """Subcommand and option parsing."""

    def setUp(self) -> None:
        self.parser = build_parser()

    def parse(self, argv: list[str]):
        return self.parser.parse_args(argv)

    def test_extract_deepseek_options(self) -> None:
        args = self.parse(
            [
                "extract",
                "--input-pdf",
                "sample.pdf",
                "--engine",
                "deepseek",
                "--ocr-purpose",
                "rich_layout_recognition",
                "--bands",
                "3",
                "--api-key-env",
                "MY_KEY",
            ]
        )
        self.assertEqual(args.engine, "deepseek")
        self.assertEqual(args.bands, 3)
        self.assertEqual(args.ocr_purpose, "rich_layout_recognition")
        self.assertEqual(args.api_key_env, "MY_KEY")
        self.assertEqual(args.work_dir, Path.cwd() / "work")

    def test_embed_options(self) -> None:
        args = self.parse(["embed", "--input-pdf", "sample.pdf", "--debug"])
        self.assertTrue(args.debug)
        self.assertFalse(args.force)
        self.assertEqual(args.output_dir, Path.cwd() / "out")

    def test_all_has_both_option_groups(self) -> None:
        args = self.parse(
            [
                "all",
                "--input-pdf",
                "sample.pdf",
                "--engine",
                "tesseract",
                "--max-font-size",
                "20",
            ]
        )
        self.assertEqual(args.engine, "tesseract")
        self.assertEqual(args.max_font_size, 20)

    def test_verify_command(self) -> None:
        args = self.parse(
            [
                "verify",
                "--source-pdf",
                "a.pdf",
                "--searchable-pdf",
                "b.pdf",
                "--ocr-json",
                "c.json",
            ]
        )
        self.assertIs(args.handler, command_verify)

    def test_input_pdf_is_required(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit):
                self.parse(["extract"])


if __name__ == "__main__":
    unittest.main()
