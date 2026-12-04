"""Invisible text layer embedding."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from ocr_embed.config import (
    DEBUG_COLOR,
    DEFAULT_BASELINE_RATIO,
    DEFAULT_FONT_SCALE,
    DEFAULT_MAX_FONT_SIZE,
    DEFAULT_MAX_SCALE,
    DEFAULT_MIN_SCALE,
    FONT_NAME,
    RENDER_MODE_DEBUG,
    RENDER_MODE_INVISIBLE,
)
from ocr_embed.errors import EmbedError
from ocr_embed.geometry import page_scale
from ocr_embed.models import OcrDocument

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class EmbedOptions:
    """Options for :func:`embed_document`."""

    debug: bool = False
    baseline_ratio: float = DEFAULT_BASELINE_RATIO
    font_scale: float = DEFAULT_FONT_SCALE
    min_scale: float = DEFAULT_MIN_SCALE
    max_scale: float = DEFAULT_MAX_SCALE
    max_font_size: float = DEFAULT_MAX_FONT_SIZE
    font_file: Path | None = None


@dataclass(slots=True)
class EmbedStats:
    """Insertion statistics returned by :func:`embed_document`."""

    pages: int = 0
    items_inserted: int = 0
    items_skipped: int = 0
    items_failed: int = 0
    chars_inserted: int = 0


def embed_document(
    input_pdf: Path,
    document: OcrDocument,
    output_pdf: Path,
    options: EmbedOptions | None = None,
) -> EmbedStats:
    """Embed the OCR spans as an invisible text layer.

    Parameters
    ----------
    input_pdf : Path
        Source PDF. It is never modified.
    document : OcrDocument
        Validated OCR document.
    output_pdf : Path
        Destination searchable PDF.
    options : EmbedOptions | None
        Embedding parameters.

    Returns
    -------
    EmbedStats
        Insertion statistics.

    Raises
    ------
    EmbedError
        If the document does not match the PDF or the output cannot be saved.
    """
    options = options or EmbedOptions()
    document.validate()
    if input_pdf.resolve() == output_pdf.resolve():
        raise EmbedError("output PDF must differ from the input PDF")

    try:
        font = (
            pymupdf.Font(fontfile=str(options.font_file))
            if options.font_file
            else pymupdf.Font("japan")
        )
    except Exception as exc:  # noqa: BLE001 - font loading has many failure modes
        raise EmbedError(f"failed to load font: {exc}") from exc
    render_mode = RENDER_MODE_DEBUG if options.debug else RENDER_MODE_INVISIBLE
    color = DEBUG_COLOR if options.debug else None

    stats = EmbedStats()
    try:
        with pymupdf.open(input_pdf) as doc:
            if len(document.pages) != doc.page_count:
                raise EmbedError(
                    f"page count mismatch: OCR JSON has {len(document.pages)}, "
                    f"PDF has {doc.page_count}"
                )
            for page_info in document.pages:
                page = doc[page_info.page_index]
                if page.rotation:
                    page.remove_rotation()
                try:
                    scale_x, scale_y = page_scale(
                        page.rect.width,
                        page.rect.height,
                        page_info.image_width,
                        page_info.image_height,
                    )
                except ValueError as exc:
                    raise EmbedError(
                        f"page {page_info.page_index + 1}: {exc}"
                    ) from exc

                page.insert_font(fontname=FONT_NAME, fontbuffer=font.buffer)
                inserted, skipped, failed, chars = _insert_page_items(
                    page, page_info.items, options, render_mode, color,
                    scale_x=scale_x, scale_y=scale_y, font=font,
                )
                stats.pages += 1
                stats.items_inserted += inserted
                stats.items_skipped += skipped
                stats.items_failed += failed
                stats.chars_inserted += chars
                LOGGER.info(
                    "page %d: inserted %d, skipped %d, failed %d",
                    page_info.page_index + 1,
                    inserted,
                    skipped,
                    failed,
                )

            try:
                doc.subset_fonts()
            except Exception as exc:  # noqa: BLE001 - subsetting is optional
                LOGGER.warning("font subsetting failed: %s", exc)
            save_pdf_atomic(doc, output_pdf)
    except EmbedError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface as a package error
        raise EmbedError(f"failed to embed text layer: {exc}") from exc

    return stats


def _insert_page_items(
    page: pymupdf.Page,
    items: list,
    options: EmbedOptions,
    render_mode: int,
    color: tuple[float, float, float] | None,
    *,
    scale_x: float,
    scale_y: float,
    font: pymupdf.Font,
) -> tuple[int, int, int, int]:
    """Insert all spans of one page and return counters."""
    inserted = 0
    skipped = 0
    failed = 0
    chars = 0
    failure_reports = 0
    for item in items:
        text = item.text.strip()
        if not text:
            skipped += 1
            continue
        width_pt = item.width * scale_x
        height_pt = item.height * scale_y
        if width_pt <= 0 or height_pt <= 0:
            skipped += 1
            continue

        fontsize = height_pt * options.font_scale
        if options.max_font_size > 0:
            fontsize = min(fontsize, options.max_font_size)
        # PyMuPDF accepts fractional sizes even though its inferred type is int.
        natural_width = font.text_length(text, fontsize=fontsize)  # type: ignore[arg-type]
        if natural_width <= 0:
            skipped += 1
            continue

        horiz_scale = min(
            max(width_pt / natural_width, options.min_scale), options.max_scale
        )
        baseline = pymupdf.Point(
            item.x * scale_x, item.y * scale_y + height_pt * options.baseline_ratio
        )
        try:
            page.insert_text(
                baseline,
                text,
                fontsize=fontsize,
                fontname=FONT_NAME,
                render_mode=render_mode,
                color=color,
                morph=(baseline, pymupdf.Matrix(horiz_scale, 1.0)),
            )
        except Exception as exc:  # noqa: BLE001 - continue with other spans
            failed += 1
            if failure_reports < 3:
                LOGGER.warning("failed to insert %r: %s", text[:40], exc)
                failure_reports += 1
            continue
        inserted += 1
        chars += len(text)
    return inserted, skipped, failed, chars


def save_pdf_atomic(doc: pymupdf.Document, output_pdf: Path) -> None:
    """Save a PDF atomically via a temporary file in the same directory."""
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_pdf.with_name(f".{output_pdf.name}.{os.getpid()}.tmp")
    temp_path.unlink(missing_ok=True)
    try:
        doc.save(str(temp_path), garbage=3, deflate=True)
        os.replace(temp_path, output_pdf)
    finally:
        temp_path.unlink(missing_ok=True)
