"""Exception hierarchy for the ocr-embed package."""

from __future__ import annotations


class OcrEmbedError(Exception):
    """Base class for all expected errors raised by this package."""


class ConfigurationError(OcrEmbedError):
    """Raised when CLI options or the runtime environment are invalid."""


class FormatError(OcrEmbedError):
    """Raised when an OCR JSON document does not match the expected schema."""


class EngineError(OcrEmbedError):
    """Raised when an OCR engine fails to produce a result."""


class EmbedError(OcrEmbedError):
    """Raised when the invisible text layer cannot be embedded."""
