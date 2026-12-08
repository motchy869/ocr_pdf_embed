"""Invisible text layer embedding."""

from __future__ import annotations

import io
import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from ocr_embed.config import (
    DEBUG_COLOR,
    DEFAULT_BASELINE_RATIO,
    DEFAULT_FONT_SCALE,
    DEFAULT_LINE_SPACING,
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

MIN_FONT_SIZE = 0.5
FONT_SIZE_SEARCH_ITERATIONS = 16
NO_BREAK_BEFORE = frozenset("、。，．・：；？！）］｝」』】〉》〕｠｣,.;:!?)]}%")
NO_BREAK_AFTER = frozenset("（［｛「『【〈《〔｟｢([{")
COMPATIBILITY_RANGES = ((0xF900, 0xFAFF), (0x2F800, 0x2FA1F))
FONT_SUBSET_FALLBACK = (
    " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    ".,;:!?-()[]{}\"'"
)
SUBSCRIPT_SUPERSCRIPT_TRANSLATION = str.maketrans(
    {
        # Subscript and superscript digits.
        **{src: dst for src, dst in zip("₀₁₂₃₄₅₆₇₈₉", "0123456789")},
        **{src: dst for src, dst in zip("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")},
        # Subscript and superscript signs.
        "₊": "+",
        "₋": "-",
        "₌": "=",
        "₍": "(",
        "₎": ")",
        "⁺": "+",
        "⁻": "-",
        "⁼": "=",
        "⁽": "(",
        "⁾": ")",
        # Subscript Latin and Greek letters (not covered by NFKC).
        **{
            src: dst
            for src, dst in zip("ₐₑₒₓₔₕₖₗₘₙₚₛₜ", "aeoxehklmnpst")
        },
        **{
            src: dst
            for src, dst in zip("ᵢᵣᵤᵥᵦᵧᵨᵩᵪ", "iruvβγρφχ")
        },
        "ⁱ": "i",
        "ⁿ": "n",
        # Placeholder and stray combining accent.
        "☐": "□",
        "\u0302": "^",
    }
)
BFCHAR_PATTERN = re.compile(
    r"^<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>$"
)
BFRANGE_PATTERN = re.compile(
    r"^<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>$"
)
BFRANGE_ARRAY_PATTERN = re.compile(
    r"^<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\[(.*)\]$"
)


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


def _subset_font(
    font_file: Path | None, text: str
) -> tuple[pymupdf.Font, bytes]:
    """Return a font and a subset buffer containing the used characters."""
    try:
        from fontTools import subset  # type: ignore[import-untyped]
        from fontTools.ttLib import TTFont  # type: ignore[import-untyped]
        from fontTools.ttLib.sfnt import (  # type: ignore[import-untyped]
            TTLibFileIsCollectionError,
        )
    except ImportError:
        LOGGER.warning(
            "fontTools is not installed; the embedded font will not be subset"
        )
        font = (
            pymupdf.Font(fontfile=str(font_file))
            if font_file
            else pymupdf.Font("japan")
        )
        return font, font.buffer

    data = (
        font_file.read_bytes()
        if font_file is not None
        else pymupdf.Font("japan").buffer
    )
    try:
        tt_font = TTFont(io.BytesIO(data))
    except TTLibFileIsCollectionError:
        tt_font = TTFont(io.BytesIO(data), fontNumber=0)
    options = subset.Options()
    options.layout_features = ["*"]
    options.name_IDs = ["*"]
    options.notdef_outline = True
    options.recalc_bounds = True
    subsetter = subset.Subsetter(options=options)
    subsetter.populate(text=text + FONT_SUBSET_FALLBACK)
    subsetter.subset(tt_font)
    output = io.BytesIO()
    tt_font.save(output)
    buffer = output.getvalue()
    return pymupdf.Font(fontbuffer=buffer), buffer


def _is_compatibility_codepoint(codepoint: int) -> bool:
    """Return whether a codepoint is in a compatibility ideograph block."""
    return any(
        low <= codepoint <= high for low, high in COMPATIBILITY_RANGES
    )


def _decode_tounicode_destination(value: str) -> str:
    """Decode a ``/ToUnicode`` CMap destination hex string."""
    if len(value) == 4:
        return chr(int(value, 16))
    if len(value) % 4 == 0:
        return bytes.fromhex(value).decode("utf-16-be", errors="replace")
    # PyMuPDF writes supplementary codepoints as variable-width hex values.
    return chr(int(value, 16))


def _encode_tounicode_destination(text: str) -> str:
    """Encode a string for a ``/ToUnicode`` CMap destination."""
    if len(text) == 1:
        return f"{ord(text):04X}"
    return text.encode("utf-16-be").hex().upper()


def _normalize_tounicode_destination(value: str) -> str:
    """Normalize compatibility ideographs in a CMap destination.

    Only compatibility ideographs are normalized. Applying NFKC to every
    destination would also convert full-width punctuation and Latin letters,
    which changes the extracted text from the OCR result.
    """
    text = _decode_tounicode_destination(value)
    if not any(_is_compatibility_codepoint(ord(char)) for char in text):
        return value
    normalized = unicodedata.normalize("NFKC", text)
    if normalized == text:
        return value
    return _encode_tounicode_destination(normalized)


def _expand_bfrange(start: int, end: int, destination: int) -> list[str]:
    """Expand one bfrange line into single-codepoint ranges.

    Compatibility ideographs do not normalize to contiguous codepoints, so
    the range cannot stay a bfrange. Single-codepoint ranges remain valid
    bfrange entries and keep the block structure intact.
    """
    entries: list[str] = []
    for offset, source in enumerate(range(start, end + 1)):
        codepoint = destination + offset
        text = chr(codepoint)
        if _is_compatibility_codepoint(codepoint):
            text = unicodedata.normalize("NFKC", text)
        entries.append(
            f"<{source:04X}> <{source:04X}> "
            f"<{_encode_tounicode_destination(text)}>"
        )
    return entries


def _fix_tounicode_cmap(data: bytes) -> bytes:
    """Normalize compatibility ideographs in a ToUnicode CMap stream.

    MuPDF builds the PDF ``/ToUnicode`` CMap from the font's cmap. Source Han
    Serif maps both unified and compatibility ideographs to the same glyphs,
    so the reverse lookup may pick a compatibility codepoint (for example
    ``U+FA41`` instead of ``U+8A5E``). That breaks text extraction and search.
    """
    if b"beginbfchar" not in data and b"beginbfrange" not in data:
        return data
    lines = data.decode("latin-1").splitlines()
    output: list[str] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped.endswith("beginbfchar"):
            index += 1
            entries: list[str] = []
            while index < len(lines) and not lines[index].strip().endswith(
                "endbfchar"
            ):
                entry = lines[index].strip()
                match = BFCHAR_PATTERN.match(entry)
                if match:
                    entries.append(
                        f"<{match.group(1)}> "
                        f"<{_normalize_tounicode_destination(match.group(2))}>"
                    )
                elif entry:
                    entries.append(entry)
                index += 1
            output.append(f"{len(entries)} beginbfchar")
            output.extend(entries)
            continue
        if stripped.endswith("beginbfrange"):
            index += 1
            entries = []
            while index < len(lines) and not lines[index].strip().endswith(
                "endbfrange"
            ):
                entry = lines[index].strip()
                match = BFRANGE_PATTERN.match(entry)
                if match:
                    start, end, destination = (
                        int(value, 16) for value in match.groups()
                    )
                    if any(
                        _is_compatibility_codepoint(codepoint)
                        for codepoint in range(
                            destination, destination + (end - start) + 1
                        )
                    ):
                        entries.extend(
                            _expand_bfrange(start, end, destination)
                        )
                    else:
                        entries.append(entry)
                else:
                    array_match = BFRANGE_ARRAY_PATTERN.match(entry)
                    if array_match:
                        destinations = re.findall(
                            r"<([0-9A-Fa-f]+)>", array_match.group(3)
                        )
                        normalized = [
                            _normalize_tounicode_destination(value)
                            for value in destinations
                        ]
                        entries.append(
                            f"<{array_match.group(1)}> "
                            f"<{array_match.group(2)}> "
                            f"[{' '.join(f'<{value}>' for value in normalized)}]"
                        )
                    elif entry:
                        entries.append(entry)
                index += 1
            output.append(f"{len(entries)} beginbfrange")
            output.extend(entries)
            continue
        output.append(lines[index])
        index += 1
    return "\n".join(output).encode("latin-1")


def _fix_document_tounicode(doc: pymupdf.Document) -> None:
    """Normalize compatibility ideographs in all font ToUnicode CMaps."""
    xrefs: set[int] = set()
    for page_index in range(doc.page_count):
        page = doc[page_index]
        for font in page.get_fonts(full=True):
            kind, value = doc.xref_get_key(font[0], "ToUnicode")
            if kind != "xref" or not value:
                continue
            try:
                xrefs.add(int(value.split()[0]))
            except ValueError:
                continue
    for xref in xrefs:
        data = doc.xref_stream(xref)
        if not data:
            continue
        fixed = _fix_tounicode_cmap(data)
        if fixed != data:
            doc.update_stream(xref, fixed)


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

    used_text = unicodedata.normalize(
        "NFC",
        "".join(
            " ".join(item.text.split())
            for page in document.pages
            for item in page.items
        ),
    ).translate(SUBSCRIPT_SUPERSCRIPT_TRANSLATION)
    try:
        font, font_buffer = _subset_font(options.font_file, used_text)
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

                page.insert_font(fontname=FONT_NAME, fontbuffer=font_buffer)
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
                _fix_document_tounicode(doc)
            except Exception as exc:  # noqa: BLE001 - keep the text layer usable
                LOGGER.warning("ToUnicode normalization failed: %s", exc)
            save_pdf_atomic(doc, output_pdf)
    except EmbedError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface as a package error
        raise EmbedError(f"failed to embed text layer: {exc}") from exc

    return stats


def _is_cjk(char: str) -> bool:
    """Return whether a character is a wide East Asian character."""
    return unicodedata.east_asian_width(char) in ("W", "F")


def _find_line_end(text: str, start: int, limit: int) -> int:
    """Return a line-break position at or before ``limit``.

    Whitespace is preferred so Latin words are not split. CJK text may break
    between any two characters. Closing punctuation stays on the current line
    and opening punctuation moves to the next line.
    """
    if limit >= len(text):
        return len(text)
    # Prefer the latest break opportunity: a space or a CJK boundary. Taking
    # the last space alone would break too early in mixed CJK/Latin text.
    space = text.rfind(" ", start, limit)
    cjk = -1
    for index in range(limit, start, -1):
        if _is_cjk(text[index - 1]) or _is_cjk(text[index]):
            cjk = index
            break
    end = max(space, cjk)
    if end <= start:
        end = limit
    while end < len(text) and text[end] in NO_BREAK_BEFORE:
        end += 1
    while end > start + 1 and text[end - 1] in NO_BREAK_AFTER:
        end -= 1
    return max(end, start + 1)


def _wrap_text(
    text: str,
    width_pt: float,
    font: pymupdf.Font,
    fontsize: float,
) -> list[str]:
    """Wrap text into lines that fit ``width_pt`` at ``fontsize``."""
    lines: list[str] = []
    start = 0
    while start < len(text):
        while start < len(text) and text[start].isspace():
            start += 1
        if start >= len(text):
            break
        low = start + 1
        high = len(text)
        best = start + 1
        while low <= high:
            mid = (low + high) // 2
            if font.text_length(text[start:mid], fontsize=fontsize) <= width_pt:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        end = _find_line_end(text, start, best)
        line = text[start:end].strip()
        if line:
            lines.append(line)
        start = end
    return lines


def _fit_font_size(
    text: str,
    width_pt: float,
    height_pt: float,
    font: pymupdf.Font,
    options: EmbedOptions,
) -> tuple[float, list[str]]:
    """Choose a font size and line breaks that fit the OCR box.

    The largest font size whose wrapped line count still fits the box height
    is selected. The block height is modelled as
    ``fontsize * ((lines - 1) * line_spacing + 1)``. This handles both
    single-line spans and the paragraph-level blocks returned by DeepSeek's
    ``rich_layout_recognition`` purpose.
    """
    max_font = height_pt
    if options.max_font_size > 0:
        max_font = min(max_font, options.max_font_size)
    max_font = max(max_font, MIN_FONT_SIZE)
    low = MIN_FONT_SIZE
    high = max_font
    best_font = low
    for _ in range(FONT_SIZE_SEARCH_ITERATIONS):
        mid = (low + high) / 2.0
        lines = _wrap_text(text, width_pt, font, mid)
        required = mid * ((len(lines) - 1) * DEFAULT_LINE_SPACING + 1.0)
        if required <= height_pt:
            best_font = mid
            low = mid
        else:
            high = mid
    font_size = max(best_font * options.font_scale, MIN_FONT_SIZE)
    if options.max_font_size > 0:
        font_size = min(font_size, options.max_font_size)
    return font_size, _wrap_text(text, width_pt, font, font_size)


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
        text = unicodedata.normalize(
            "NFC", " ".join(item.text.split())
        ).translate(SUBSCRIPT_SUPERSCRIPT_TRANSLATION)
        if not text:
            skipped += 1
            continue
        width_pt = item.width * scale_x
        height_pt = item.height * scale_y
        if width_pt <= 0 or height_pt <= 0:
            skipped += 1
            continue
        if font.text_length(text, fontsize=1.0) <= 0:
            skipped += 1
            continue

        fontsize, lines = _fit_font_size(
            text, width_pt, height_pt, font, options
        )
        if not lines:
            skipped += 1
            continue
        if len(lines) == 1:
            first_baseline = (
                item.y * scale_y + height_pt * options.baseline_ratio
            )
            line_step = 0.0
        else:
            first_baseline = (
                item.y * scale_y + fontsize * options.baseline_ratio
            )
            line_step = (height_pt - fontsize) / (len(lines) - 1)
            line_step = max(line_step, fontsize)
        item_failed = False
        for line_index, line in enumerate(lines):
            line_width = font.text_length(line, fontsize=fontsize)
            if line_width <= 0:
                failed += 1
                if failure_reports < 3:
                    LOGGER.warning(
                        "failed to insert %r: zero text width", line[:40]
                    )
                    failure_reports += 1
                item_failed = True
                break
            if len(lines) == 1:
                horiz_scale = min(
                    max(width_pt / line_width, options.min_scale),
                    options.max_scale,
                )
            elif line_width > width_pt:
                horiz_scale = max(width_pt / line_width, options.min_scale)
            else:
                horiz_scale = 1.0
            baseline = pymupdf.Point(
                item.x * scale_x,
                first_baseline + line_index * line_step,
            )
            try:
                page.insert_text(
                    baseline,
                    line,
                    fontsize=fontsize,
                    fontname=FONT_NAME,
                    render_mode=render_mode,
                    color=color,
                    morph=(baseline, pymupdf.Matrix(horiz_scale, 1.0)),
                )
            except Exception as exc:  # noqa: BLE001 - continue with other spans
                failed += 1
                if failure_reports < 3:
                    LOGGER.warning("failed to insert %r: %s", line[:40], exc)
                    failure_reports += 1
                item_failed = True
                break
        if item_failed:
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
