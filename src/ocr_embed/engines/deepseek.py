"""DeepSeek hosted OCR engine with grounding boxes."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from ocr_embed.config import (
    DEFAULT_API_BASE,
    DEFAULT_API_KEY_ENV,
    DEFAULT_BAND_DPI,
    DEFAULT_BAND_OVERLAP,
    DEFAULT_BANDS,
    DEFAULT_OCR_PURPOSE,
    DEFAULT_RETRIES,
    DEFAULT_TIMEOUT,
)
from ocr_embed.engines.deepseek_parsing import dedupe_items, parse_page_text
from ocr_embed.errors import ConfigurationError, EngineError
from ocr_embed.geometry import map_band_items
from ocr_embed.models import OcrDocument, OcrItem, OcrPage, write_json_atomic

LOGGER = logging.getLogger(__name__)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


@dataclass(slots=True)
class DeepSeekOptions:
    """Options for :class:`DeepSeekEngine`."""

    api_base: str = DEFAULT_API_BASE
    api_key_env: str = DEFAULT_API_KEY_ENV
    api_key: str | None = None
    api_key_file: Path | None = None
    purpose: str = DEFAULT_OCR_PURPOSE
    bands: int = DEFAULT_BANDS
    band_dpi: int = DEFAULT_BAND_DPI
    band_overlap: int = DEFAULT_BAND_OVERLAP
    response_path: Path | None = None
    save_response: Path | None = None
    retries: int = DEFAULT_RETRIES
    timeout: float = DEFAULT_TIMEOUT


@dataclass(slots=True)
class BandMeta:
    """Geometry of one rendered page band."""

    page_index: int
    band_index: int
    image_path: Path
    top_pt: float
    bottom_pt: float
    core_top_pt: float
    page_height_pt: float


class DeepSeekEngine:
    """OCR engine backed by the DeepSeek OCR API."""

    name = "deepseek"

    def __init__(self, options: DeepSeekOptions | None = None) -> None:
        self.options = options or DeepSeekOptions()

    def extract(self, input_pdf: Path, pages_dir: Path) -> OcrDocument:
        """Recognize the PDF (whole file or page bands) and return a document."""
        options = self.options
        if options.response_path is not None:
            LOGGER.info("replaying OCR response %s", options.response_path)
            payload = _load_response(options.response_path)
            if options.save_response is not None:
                write_json_atomic(options.save_response, payload)
            return response_to_document(payload, input_pdf, options.purpose)

        key, source = resolve_api_key(
            options.api_key, options.api_key_file, options.api_key_env
        )
        LOGGER.info("using DeepSeek API key from %s", source)
        if options.bands > 1:
            return self._extract_bands(input_pdf, pages_dir, key)
        payload = self._call_ocr(input_pdf, key, mime_type="application/pdf")
        if options.save_response is not None:
            write_json_atomic(options.save_response, payload)
        return response_to_document(payload, input_pdf, options.purpose)

    def _extract_bands(
        self, input_pdf: Path, pages_dir: Path, api_key: str
    ) -> OcrDocument:
        """Recognize horizontal bands and merge them into page coordinates."""
        options = self.options
        band_dir = pages_dir / "bands"
        metas = render_band_images(
            input_pdf,
            band_dir,
            bands=options.bands,
            dpi=options.band_dpi,
            overlap_px=options.band_overlap,
        )
        pages_items: dict[int, list[OcrItem]] = {}
        engine_version = ""
        for meta in metas:
            payload = self._call_ocr(
                meta.image_path, api_key, mime_type="image/png"
            )
            if not engine_version:
                engine_version = str(payload.get("id", ""))
            if options.save_response is not None:
                target = options.save_response.with_name(
                    f"{options.save_response.stem}"
                    f"_p{meta.page_index:03d}_b{meta.band_index:02d}.json"
                )
                write_json_atomic(target, payload)
            raw_pages = payload.get("pages", [])
            if not raw_pages:
                raise EngineError(
                    f"empty OCR response for page {meta.page_index + 1} "
                    f"band {meta.band_index + 1}"
                )
            page = raw_pages[0]
            if page.get("finish_reason") == "length":
                LOGGER.warning(
                    "page %d band %d was truncated",
                    meta.page_index + 1,
                    meta.band_index + 1,
                )
            items = parse_page_text(str(page.get("text", "")))
            pages_items.setdefault(meta.page_index, []).extend(
                map_band_items(
                    items,
                    band_top_pt=meta.top_pt,
                    band_bottom_pt=meta.bottom_pt,
                    core_top_pt=meta.core_top_pt,
                    page_height_pt=meta.page_height_pt,
                    band_index=meta.band_index,
                )
            )

        with pymupdf.open(input_pdf) as doc:
            page_count = doc.page_count
        pages = [
            OcrPage(
                page_index=index,
                image_width=1000,
                image_height=1000,
                items=dedupe_items(pages_items.get(index, [])),
            )
            for index in range(page_count)
        ]
        return OcrDocument(
            source_pdf=str(input_pdf.resolve()),
            engine=self.name,
            engine_version=engine_version or None,
            pages=pages,
            metadata={
                "purpose": options.purpose,
                "coordinate_system": "normalized_1000",
                "bands": options.bands,
            },
        )

    def _call_ocr(self, path: Path, api_key: str, *, mime_type: str) -> dict[str, Any]:
        """POST one file to the OCR endpoint, retrying transient failures."""
        try:
            import requests
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ConfigurationError(
                "The DeepSeek engine requires the 'requests' package. "
                "Install it with: pip install \"ocr-embed[deepseek]\""
            ) from exc

        options = self.options
        url = options.api_base.rstrip("/") + "/v1/tools/ocr"
        last_message = "unknown error"
        for attempt in range(options.retries + 1):
            try:
                with path.open("rb") as handle:
                    response = requests.post(
                        url,
                        headers={"Authorization": f"Bearer {api_key}"},
                        files={"file": (path.name, handle, mime_type)},
                        data={"purpose": options.purpose},
                        timeout=(10.0, options.timeout),
                    )
            except requests.RequestException as exc:
                last_message = str(exc)
                LOGGER.warning(
                    "OCR request failed (%s), attempt %d/%d",
                    exc,
                    attempt + 1,
                    options.retries + 1,
                )
            else:
                if response.status_code in RETRYABLE_STATUS and attempt < options.retries:
                    LOGGER.warning(
                        "OCR API returned %d, retrying (%d/%d)",
                        response.status_code,
                        attempt + 1,
                        options.retries + 1,
                    )
                elif response.status_code >= 400:
                    raise EngineError(
                        f"DeepSeek OCR API returned {response.status_code}: "
                        f"{response.text[:500]}"
                    )
                else:
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        raise EngineError(
                            "DeepSeek OCR API returned invalid JSON"
                        ) from exc
                    if "error" in payload:
                        raise EngineError(f"DeepSeek OCR error: {payload['error']}")
                    return payload
            if attempt < options.retries:
                time.sleep(min(2.0**attempt, 30.0))
        raise EngineError(
            f"DeepSeek OCR request failed after {options.retries + 1} attempts: "
            f"{last_message}"
        )


def resolve_api_key(
    api_key: str | None, api_key_file: Path | None, api_key_env: str
) -> tuple[str, str]:
    """Resolve the API key and report where it came from.

    Priority: ``api_key`` > ``api_key_file`` > environment variable.
    """
    if api_key:
        return api_key.strip(), "--api-key"
    if api_key_file is not None:
        if not api_key_file.is_file():
            raise ConfigurationError(f"API key file not found: {api_key_file}")
        value = api_key_file.read_text(encoding="utf-8-sig").strip()
        if not value:
            raise ConfigurationError(f"API key file is empty: {api_key_file}")
        return value, f"--api-key-file {api_key_file}"
    value = os.environ.get(api_key_env, "").strip()
    if value:
        return value, f"environment variable {api_key_env}"
    raise ConfigurationError(
        "DeepSeek API key not found. Pass --api-key or --api-key-file, set the "
        f"{api_key_env} environment variable, or use --ocr-response to replay "
        "a saved response."
    )


def _load_response(path: Path) -> dict[str, Any]:
    """Load a saved OCR API response from disk."""
    if not path.is_file():
        raise ConfigurationError(f"OCR response not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EngineError(f"invalid OCR response JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise EngineError("OCR response must be a JSON object")
    return payload


def response_to_document(
    payload: dict[str, Any], source_pdf: Path, purpose: str
) -> OcrDocument:
    """Convert an OCR API response into a validated document."""
    raw_pages = payload.get("pages")
    if not isinstance(raw_pages, list) or not raw_pages:
        raise EngineError("DeepSeek OCR response contains no pages")

    pages: list[OcrPage] = []
    total_items = 0
    failed_pages = 0
    for page in sorted(raw_pages, key=lambda item: int(item.get("index", 0))):
        index = int(page.get("index", len(pages)))
        text = str(page.get("text", ""))
        if page.get("finish_reason") == "length":
            LOGGER.warning("page %d was truncated", index + 1)
        if page.get("finish_reason") == "length" or not text.strip():
            failed_pages += 1
        items = parse_page_text(text)
        total_items += len(items)
        pages.append(
            OcrPage(
                page_index=index,
                image_width=1000,
                image_height=1000,
                items=items,
            )
        )
    if total_items == 0 and failed_pages < len(raw_pages):
        raise EngineError(
            "no <|ref|>/<|box|> spans found in the OCR response; "
            "use --ocr-purpose rich_layout_recognition"
        )
    return OcrDocument(
        source_pdf=str(source_pdf.resolve()),
        engine="deepseek",
        engine_version=str(payload.get("id", "")) or None,
        pages=pages,
        metadata={"purpose": purpose, "coordinate_system": "normalized_1000"},
    )


def render_band_images(
    input_pdf: Path,
    band_dir: Path,
    *,
    bands: int,
    dpi: int,
    overlap_px: int,
) -> list[BandMeta]:
    """Render each page into overlapping horizontal bands as PNG files."""
    if bands < 1:
        raise ConfigurationError("--bands must be >= 1")
    band_dir.mkdir(parents=True, exist_ok=True)
    metas: list[BandMeta] = []
    with pymupdf.open(input_pdf) as doc:
        for page_index in range(doc.page_count):
            page = doc[page_index]
            if page.rotation:
                page.remove_rotation()
            page_width = page.rect.width
            page_height = page.rect.height
            band_height = page_height / bands
            overlap_pt = overlap_px * 72.0 / dpi
            for band_index in range(bands):
                core_top = band_index * band_height
                core_bottom = core_top + band_height
                top = max(0.0, core_top - overlap_pt / 2.0)
                bottom = min(page_height, core_bottom + overlap_pt / 2.0)
                clip = pymupdf.Rect(0.0, top, page_width, bottom)
                pix = page.get_pixmap(dpi=dpi, clip=clip)
                image_path = band_dir / f"page_{page_index:03d}_band_{band_index:02d}.png"
                pix.save(image_path)
                metas.append(
                    BandMeta(
                        page_index=page_index,
                        band_index=band_index,
                        image_path=image_path,
                        top_pt=top,
                        bottom_pt=bottom,
                        core_top_pt=core_top,
                        page_height_pt=page_height,
                    )
                )
                LOGGER.info(
                    "page %d band %d/%d: %dx%d px",
                    page_index + 1,
                    band_index + 1,
                    bands,
                    pix.width,
                    pix.height,
                )
    return metas
