"""Verification of a generated searchable PDF."""

from __future__ import annotations

import logging
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pymupdf

from ocr_embed.config import (
    DEFAULT_PIXEL_TOLERANCE,
    DEFAULT_SEARCH_TERMS,
    DEFAULT_VERIFY_DPI,
    SEARCH_PREFIX_LENGTHS,
)
from ocr_embed.errors import EmbedError
from ocr_embed.models import OcrDocument, write_json_atomic

LOGGER = logging.getLogger(__name__)

SEARCH_FLAGS = pymupdf.TEXTFLAGS_TEXT

#: Unicode minus and hyphen variants folded to ASCII ``-`` for text matching.
MINUS_VARIANTS = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2212": "-",
        "\u2044": "/",
    }
)


@dataclass(slots=True)
class VerifyOptions:
    """Options for :func:`verify_documents`."""

    dpi: int = DEFAULT_VERIFY_DPI
    pixel_tolerance: float = DEFAULT_PIXEL_TOLERANCE
    num_search_terms: int = DEFAULT_SEARCH_TERMS


def verify_documents(
    source_pdf: Path,
    searchable_pdf: Path,
    document: OcrDocument,
    report_path: Path,
    options: VerifyOptions | None = None,
) -> bool:
    """Verify appearance, text extraction and searchability.

    Parameters
    ----------
    source_pdf : Path
        Original PDF.
    searchable_pdf : Path
        Generated PDF with the invisible text layer.
    document : OcrDocument
        OCR document used to build the searchable PDF.
    report_path : Path
        Destination JSON report.
    options : VerifyOptions | None
        Verification parameters.

    Returns
    -------
    bool
        True if all pages pass.

    Raises
    ------
    EmbedError
        If the PDFs cannot be opened or the page counts differ.
    """
    options = options or VerifyOptions()
    report: dict[str, Any] = {
        "source_pdf": str(source_pdf),
        "searchable_pdf": str(searchable_pdf),
        "dpi": options.dpi,
        "pixel_tolerance": options.pixel_tolerance,
        "pages": [],
        "ok": False,
    }
    try:
        with pymupdf.open(source_pdf) as src, pymupdf.open(searchable_pdf) as out:
            if src.page_count != out.page_count:
                report["error"] = (
                    f"page count mismatch: source={src.page_count}, "
                    f"output={out.page_count}"
                )
                write_json_atomic(report_path, report)
                return False

            ok = True
            for index in range(src.page_count):
                src_pix = src[index].get_pixmap(dpi=options.dpi)
                out_pix = out[index].get_pixmap(dpi=options.dpi)
                num_diff, max_diff = compare_samples(src_pix.samples, out_pix.samples)
                total = max(len(src_pix.samples), 1)
                diff_ratio = num_diff / total

                # PyMuPDF is unannotated; get_text("text") always returns str.
                text = cast(str, out[index].get_text("text")).strip()
                terms = collect_search_terms(document, index, options.num_search_terms)
                hits = {term: search_hits(out[index], term) for term in terms}
                found = sum(1 for count in hits.values() if count > 0)
                page_ok = (
                    diff_ratio <= options.pixel_tolerance
                    and (len(text) > 0 or not terms)
                    and found == len(terms)
                )
                ok = ok and page_ok
                report["pages"].append(
                    {
                        "page_index": index,
                        "pixel_diff_bytes": num_diff,
                        "pixel_diff_ratio": diff_ratio,
                        "pixel_max_abs_diff": max_diff,
                        "text_chars": len(text),
                        "text_preview": text[:120].replace("\n", " / "),
                        "search_terms": terms,
                        "search_hits": hits,
                        "search_terms_found": found,
                        "page_ok": page_ok,
                    }
                )
                LOGGER.info(
                    "page %d: pixdiff=%.6f max_abs=%d chars=%d search=%d/%d ok=%s",
                    index + 1,
                    diff_ratio,
                    max_diff,
                    len(text),
                    found,
                    len(terms),
                    page_ok,
                )
            report["ok"] = ok
    except Exception as exc:  # noqa: BLE001 - report and fail verification
        raise EmbedError(f"verification failed: {exc}") from exc

    write_json_atomic(report_path, report)
    return bool(report["ok"])


def compare_samples(a: bytes, b: bytes) -> tuple[int, int]:
    """Return ``(num_differing_bytes, max_abs_diff)`` for two sample buffers."""
    if a == b:
        return 0, 0
    if len(a) != len(b):
        return max(len(a), len(b)), 255
    num_diff = 0
    max_diff = 0
    for x, y in zip(a, b):
        delta = abs(x - y)
        if delta:
            num_diff += 1
            if delta > max_diff:
                max_diff = delta
    return num_diff, max_diff


def collect_search_terms(
    document: OcrDocument, page_index: int, limit: int
) -> list[str]:
    """Pick long, whitespace-free OCR strings for the search test."""
    if page_index >= len(document.pages):
        return []
    candidates = {
        item.text.strip()
        for item in document.pages[page_index].items
        if len(item.text.strip()) >= 2
        and not any(char.isspace() for char in item.text.strip())
    }
    return sorted(candidates, key=len, reverse=True)[:limit]


def _normalize_search_text(text: str) -> str:
    """Normalize text for the substring fallback.

    NFKC expands superscript and subscript characters, and the embedded text
    uses ASCII signs, so Unicode minus and hyphen variants are folded to ``-``
    as well.
    """
    normalized = unicodedata.normalize("NFKC", "".join(text.split()))
    return normalized.translate(MINUS_VARIANTS)


def search_hits(page: pymupdf.Page, term: str) -> int:
    """Count search hits, falling back for wrapped and vertical text.

    Long OCR strings can span multiple inserted lines, table cells can wrap
    after a few characters, and vertical headers are extracted one character
    per line. Try progressively shorter prefixes, then compare the normalized
    extracted text as a last resort.
    """
    hits = len(page.search_for(term, flags=SEARCH_FLAGS))
    if hits == 0:
        for length in SEARCH_PREFIX_LENGTHS:
            if len(term) > length:
                hits = len(
                    page.search_for(term[:length], flags=SEARCH_FLAGS)
                )
                if hits:
                    break
    if hits == 0:
        needle = _normalize_search_text(term)
        haystack = _normalize_search_text(page.get_text("text"))
        if needle and needle in haystack:
            hits = 1
    return hits
