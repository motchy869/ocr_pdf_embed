"""High-level pipeline orchestration."""

from __future__ import annotations

import logging
from pathlib import Path

from ocr_embed.embedding import EmbedOptions, EmbedStats, embed_document
from ocr_embed.engines.base import OcrEngine
from ocr_embed.errors import ConfigurationError
from ocr_embed.models import OcrDocument, load_document, save_document

LOGGER = logging.getLogger(__name__)


def default_json_path(input_pdf: Path, work_dir: Path) -> Path:
    """Return the default OCR JSON path for an input PDF."""
    return work_dir / f"{input_pdf.stem}.ocr.json"


def default_output_pdf(input_pdf: Path, output_dir: Path, debug: bool) -> Path:
    """Return the default output PDF path for an input PDF."""
    suffix = "_debug.pdf" if debug else "_searchable.pdf"
    return output_dir / f"{input_pdf.stem}{suffix}"


def run_extract(
    input_pdf: Path,
    json_path: Path,
    engine: OcrEngine,
    pages_dir: Path,
) -> OcrDocument:
    """Run an OCR engine and write the OCR JSON.

    Parameters
    ----------
    input_pdf : Path
        Source PDF.
    json_path : Path
        Destination OCR JSON.
    engine : OcrEngine
        OCR backend.
    pages_dir : Path
        Directory for rendered page images.

    Returns
    -------
    OcrDocument
        Recognized document.
    """
    if not input_pdf.is_file():
        raise ConfigurationError(f"input PDF not found: {input_pdf}")
    document = engine.extract(input_pdf, pages_dir)
    save_document(json_path, document)
    LOGGER.info(
        "wrote OCR JSON %s (pages=%d, items=%d)",
        json_path,
        len(document.pages),
        document.item_count(),
    )
    return document


def run_embed(
    input_pdf: Path,
    json_path: Path,
    output_pdf: Path,
    options: EmbedOptions | None = None,
    *,
    force: bool = False,
) -> EmbedStats:
    """Load an OCR JSON and embed the invisible text layer.

    Parameters
    ----------
    input_pdf : Path
        Source PDF.
    json_path : Path
        OCR JSON path.
    output_pdf : Path
        Destination searchable PDF.
    options : EmbedOptions | None
        Embedding parameters.
    force : bool
        Allow overwriting an existing output PDF.

    Returns
    -------
    EmbedStats
        Insertion statistics.
    """
    if not input_pdf.is_file():
        raise ConfigurationError(f"input PDF not found: {input_pdf}")
    if output_pdf.exists() and not force:
        raise ConfigurationError(
            f"output PDF already exists: {output_pdf} (pass --force to overwrite)"
        )
    document = load_document(json_path)
    stats = embed_document(input_pdf, document, output_pdf, options)
    LOGGER.info(
        "wrote searchable PDF %s (pages=%d, items=%d, chars=%d, failed=%d)",
        output_pdf,
        stats.pages,
        stats.items_inserted,
        stats.chars_inserted,
        stats.items_failed,
    )
    return stats
