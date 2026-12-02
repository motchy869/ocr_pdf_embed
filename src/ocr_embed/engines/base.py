"""OCR engine protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from ocr_embed.models import OcrDocument


class OcrEngine(Protocol):
    """Interface implemented by all OCR backends."""

    name: str

    def extract(self, input_pdf: Path, pages_dir: Path) -> OcrDocument:
        """Recognize a PDF and return a validated OCR document."""
        ...
