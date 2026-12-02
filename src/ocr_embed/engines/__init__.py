"""OCR engine interfaces and factory."""

from __future__ import annotations

from ocr_embed.engines.base import OcrEngine

__all__ = ["OcrEngine", "create_engine"]


def create_engine(name: str, **options: object) -> OcrEngine:
    """Instantiate an engine by name.

    Parameters
    ----------
    name : str
        ``tesseract`` or ``deepseek``.
    **options : object
        Engine-specific options forwarded to the constructor.

    Returns
    -------
    OcrEngine
        Engine instance.

    Raises
    ------
    ValueError
        If the engine name is unknown.
    """
    if name == "tesseract":
        from ocr_embed.engines.tesseract import TesseractEngine, TesseractOptions

        return TesseractEngine(TesseractOptions(**options))  # type: ignore[arg-type]
    if name == "deepseek":
        from ocr_embed.engines.deepseek import DeepSeekEngine, DeepSeekOptions

        return DeepSeekEngine(DeepSeekOptions(**options))  # type: ignore[arg-type]
    raise ValueError(f"unknown OCR engine: {name}")
