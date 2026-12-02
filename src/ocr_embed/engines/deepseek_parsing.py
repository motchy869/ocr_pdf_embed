"""Pure parsing helpers for DeepSeek OCR API responses.

The OCR API returns page text containing layout tokens such as::

    <｜ref｜>text<｜/ref｜><｜box｜>[[39,138,959,999]]<｜/box｜> 認識文字列

Delimiters may use ASCII or full-width vertical bars, and tables are returned
as one box followed by an HTML ``<table>`` fragment.
"""

from __future__ import annotations

import html
import json
import re

from ocr_embed.config import NORMALIZED_COORD_MAX
from ocr_embed.models import OcrItem

REF_BOX_PATTERN = re.compile(
    r"<[|｜]ref[|｜]>(.*?)<[|｜]/ref[|｜]>\s*"
    r"<[|｜]box[|｜]>(.*?)<[|｜]/box[|｜]>",
    re.DOTALL,
)
SPECIAL_TOKEN_PATTERN = re.compile(r"<[|｜][^|｜]*[|｜]>")
HTML_ROW_PATTERN = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
HTML_CELL_PATTERN = re.compile(r"<t[dh]([^>]*)>(.*?)</t[dh]>", re.DOTALL | re.IGNORECASE)
HTML_COLSPAN_PATTERN = re.compile(r'colspan\s*=\s*"?(\d+)', re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
MD_HEADING_PATTERN = re.compile(r"^#+\s*")
REPETITION_PATTERN = re.compile(r"(.{1,6}?)\1{4,}")

LAYOUT_LABELS = {
    "text",
    "title",
    "sub_title",
    "table",
    "figure",
    "image",
    "header",
    "footer",
    "list",
    "formula",
    "caption",
    "page_header",
    "page_footer",
    "other",
}


def clean_ref_text(text: str) -> str:
    """Remove special tokens, Markdown headings and repetition loops."""
    value = SPECIAL_TOKEN_PATTERN.sub("", text)
    value = MD_HEADING_PATTERN.sub("", value.strip())
    value = re.sub(r"\s+", " ", value).strip()
    return REPETITION_PATTERN.sub(r"\1", value)


def _strip_html(value: str) -> str:
    """Remove HTML tags and normalize whitespace."""
    text = re.sub(r"\s+", " ", html.unescape(HTML_TAG_PATTERN.sub("", value))).strip()
    return REPETITION_PATTERN.sub(r"\1", text)


def parse_html_table_items(html_text: str, box: list[float]) -> list[OcrItem]:
    """Split an HTML table into cell items with proportional boxes.

    Row heights and cell widths are distributed evenly inside the table box
    (colspan aware), because the OCR API provides only the table-level box.

    Parameters
    ----------
    html_text : str
        HTML fragment beginning with ``<table>``.
    box : list[float]
        Table region ``[x1, y1, x2, y2]`` in 0-1000 normalized coordinates.

    Returns
    -------
    list[OcrItem]
        One item per non-empty cell.
    """
    rows = HTML_ROW_PATTERN.findall(html_text)
    if not rows:
        return []
    parsed_rows: list[list[tuple[int, str]]] = []
    for row_html in rows:
        cells: list[tuple[int, str]] = []
        for attrs, cell_html in HTML_CELL_PATTERN.findall(row_html):
            span_match = HTML_COLSPAN_PATTERN.search(attrs)
            colspan = max(int(span_match.group(1)), 1) if span_match else 1
            cells.append((colspan, _strip_html(cell_html)))
        parsed_rows.append(cells)

    x1, y1, x2, y2 = box
    total_cols = max((sum(span for span, _ in row) for row in parsed_rows), default=0)
    if total_cols <= 0:
        return []
    row_height = (y2 - y1) / len(parsed_rows)
    items: list[OcrItem] = []
    for row_index, cells in enumerate(parsed_rows):
        cursor = x1
        for colspan, text in cells:
            cell_width = (x2 - x1) * colspan / total_cols
            if text:
                items.append(
                    OcrItem(
                        text=text,
                        x=cursor,
                        y=y1 + row_index * row_height,
                        width=cell_width,
                        height=row_height,
                    )
                )
            cursor += cell_width
    return items


def dedupe_items(items: list[OcrItem]) -> list[OcrItem]:
    """Drop repetition loops and duplicated boxes from model output.

    Decoding loops often alternate a few different texts (A, B, A, B, ...), so
    consecutive duplicate detection alone is insufficient. Items that share
    the same normalized text at the same position, or the exact same box, are
    kept only once.
    """
    result: list[OcrItem] = []
    seen_boxes: set[tuple[int, int, int, int]] = set()
    seen_texts: set[tuple[str, int, int]] = set()
    last_text: str | None = None
    repeats = 0
    for item in items:
        if item.text == last_text:
            repeats += 1
            if repeats >= 3:
                continue
        else:
            last_text = item.text
            repeats = 0
        box_key = (
            round(item.x),
            round(item.y),
            round(item.width),
            round(item.height),
        )
        text_key = (
            re.sub(r"\s+", "", item.text),
            round(item.y),
            round(item.x),
        )
        if box_key in seen_boxes or text_key in seen_texts:
            continue
        seen_boxes.add(box_key)
        seen_texts.add(text_key)
        result.append(item)
    return result


def parse_page_text(page_text: str) -> list[OcrItem]:
    """Convert one DeepSeek OCR page text into normalized items.

    Parameters
    ----------
    page_text : str
        Raw ``pages[].text`` value from the OCR response.

    Returns
    -------
    list[OcrItem]
        Items in the 0-1000 normalized coordinate system.
    """
    matches = list(REF_BOX_PATTERN.finditer(page_text))
    items: list[OcrItem] = []
    for index, match in enumerate(matches):
        label = clean_ref_text(match.group(1))
        content_end = (
            matches[index + 1].start() if index + 1 < len(matches) else len(page_text)
        )
        text = clean_ref_text(page_text[match.end() : content_end])
        if not text and label.lower() not in LAYOUT_LABELS:
            # Fallback for the documented format where the text is inside ref.
            text = label
        if not text or text.lower() in LAYOUT_LABELS:
            continue
        try:
            boxes = json.loads(match.group(2))
        except json.JSONDecodeError:
            continue
        if not isinstance(boxes, list):
            continue
        is_table = label.lower() == "table" and "<table" in text.lower()
        for box in boxes:
            if not (isinstance(box, list) and len(box) == 4):
                continue
            try:
                x1, y1, x2, y2 = (float(value) for value in box)
            except (TypeError, ValueError):
                continue
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            x1 = min(max(x1, 0.0), NORMALIZED_COORD_MAX)
            y1 = min(max(y1, 0.0), NORMALIZED_COORD_MAX)
            x2 = min(max(x2, 0.0), NORMALIZED_COORD_MAX)
            y2 = min(max(y2, 0.0), NORMALIZED_COORD_MAX)
            if x2 <= x1 or y2 <= y1:
                continue
            if is_table:
                items.extend(parse_html_table_items(text, [x1, y1, x2, y2]))
                continue
            items.append(
                OcrItem(
                    text=text,
                    x=x1,
                    y=y1,
                    width=x2 - x1,
                    height=y2 - y1,
                )
            )
    return dedupe_items(items)
