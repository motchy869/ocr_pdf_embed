"""Coordinate helpers for OCR pixel boxes and page-normalized boxes."""

from __future__ import annotations

from ocr_embed.config import NORMALIZED_COORD_MAX
from ocr_embed.models import OcrItem


def page_scale(
    page_width_pt: float, page_height_pt: float, image_width: int, image_height: int
) -> tuple[float, float]:
    """Return the conversion factors from image pixels to PDF points.

    Parameters
    ----------
    page_width_pt, page_height_pt : float
        Displayed page size in PDF points.
    image_width, image_height : int
        OCR image size in pixels.

    Returns
    -------
    tuple[float, float]
        ``(scale_x, scale_y)`` such that ``pt = px * scale``.

    Raises
    ------
    ValueError
        If an image dimension is not positive.
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    return page_width_pt / image_width, page_height_pt / image_height


def map_band_items(
    items: list[OcrItem],
    *,
    band_top_pt: float,
    band_bottom_pt: float,
    core_top_pt: float,
    page_height_pt: float,
    band_index: int,
    normalized_max: float = NORMALIZED_COORD_MAX,
) -> list[OcrItem]:
    """Map band-normalized items into page-normalized items.

    Items whose vertical center lies in the top overlap of a lower band are
    dropped, because the previous band already covers that region.

    Parameters
    ----------
    items : list[OcrItem]
        Items in the band's 0..``normalized_max`` coordinate system.
    band_top_pt : float
        Top edge of the rendered band in PDF points.
    band_bottom_pt : float
        Bottom edge of the rendered band in PDF points.
    core_top_pt : float
        Top edge of the band's non-overlapping core in PDF points.
    page_height_pt : float
        Displayed page height in PDF points.
    band_index : int
        Zero-based band index on the page.
    normalized_max : float
        Normalization range used by the OCR engine.

    Returns
    -------
    list[OcrItem]
        Items whose ``y`` and ``height`` are normalized to the whole page.
    """
    if page_height_pt <= 0:
        raise ValueError("page height must be positive")
    clip_height = band_bottom_pt - band_top_pt
    mapped: list[OcrItem] = []
    for item in items:
        y_pt = band_top_pt + item.y / normalized_max * clip_height
        height_pt = item.height / normalized_max * clip_height
        center = y_pt + height_pt / 2.0
        if band_index > 0 and center < core_top_pt:
            continue
        mapped.append(
            OcrItem(
                text=item.text,
                x=item.x,
                y=y_pt / page_height_pt * normalized_max,
                width=item.width,
                height=height_pt / page_height_pt * normalized_max,
                conf=item.conf,
            )
        )
    return mapped
