"""Typed OCR document model and JSON persistence.

The schema is compatible with the prototype artifacts:

``pages[].items[]`` carry ``text`` and a pixel/normalized rectangle
(``x``, ``y``, ``width``, ``height``). Engines that return page-normalized
boxes store ``image_width = image_height = 1000``.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ocr_embed.config import SCHEMA_VERSION
from ocr_embed.errors import FormatError

RESERVED_KEYS = {"schema_version", "source_pdf", "engine", "engine_version", "pages"}


@dataclass(slots=True)
class OcrItem:
    """One recognized text span with its bounding box."""

    text: str
    x: float
    y: float
    width: float
    height: float
    conf: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON representation of this item."""
        data: dict[str, Any] = {
            "text": self.text,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "width": round(self.width, 2),
            "height": round(self.height, 2),
        }
        if self.conf is not None:
            data["conf"] = round(self.conf, 2)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], context: str = "item") -> "OcrItem":
        """Build and validate an item from a JSON mapping."""
        if not isinstance(data, Mapping):
            raise FormatError(f"{context}: expected an object")
        text = data.get("text")
        if not isinstance(text, str):
            raise FormatError(f"{context}: 'text' must be a string")
        item = cls(
            text=text,
            x=_require_number(data, "x", context),
            y=_require_number(data, "y", context),
            width=_require_number(data, "width", context),
            height=_require_number(data, "height", context),
            conf=_optional_number(data, "conf", context),
        )
        item.validate(context)
        return item

    def validate(self, context: str = "item") -> None:
        """Validate the rectangle and text type."""
        if not math.isfinite(self.x) or not math.isfinite(self.y):
            raise FormatError(f"{context}: coordinates must be finite")
        if self.width <= 0 or self.height <= 0:
            raise FormatError(f"{context}: width and height must be positive")


@dataclass(slots=True)
class OcrPage:
    """One OCR page with its image dimensions and spans."""

    page_index: int
    image_width: int
    image_height: int
    items: list[OcrItem] = field(default_factory=list)
    rotation: int = 0
    image_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON representation of this page."""
        data: dict[str, Any] = {
            "page_index": self.page_index,
            "rotation": self.rotation,
            "image_width": self.image_width,
            "image_height": self.image_height,
        }
        if self.image_path is not None:
            data["image_path"] = self.image_path
        data["items"] = [item.to_dict() for item in self.items]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], context: str = "page") -> "OcrPage":
        """Build and validate a page from a JSON mapping."""
        if not isinstance(data, Mapping):
            raise FormatError(f"{context}: expected an object")
        try:
            page_index = int(data["page_index"])
            image_width = int(data["image_width"])
            image_height = int(data["image_height"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FormatError(
                f"{context}: page_index/image_width/image_height are required integers"
            ) from exc
        if page_index < 0:
            raise FormatError(f"{context}: page_index must be non-negative")
        if image_width <= 0 or image_height <= 0:
            raise FormatError(f"{context}: image dimensions must be positive")
        raw_items = data.get("items", [])
        if not isinstance(raw_items, list):
            raise FormatError(f"{context}: 'items' must be a list")
        items = [
            OcrItem.from_dict(item, f"{context}.items[{index}]")
            for index, item in enumerate(raw_items)
        ]
        rotation = data.get("rotation", 0)
        try:
            rotation = int(rotation)
        except (TypeError, ValueError) as exc:
            raise FormatError(f"{context}: 'rotation' must be an integer") from exc
        image_path = data.get("image_path")
        if image_path is not None and not isinstance(image_path, str):
            raise FormatError(f"{context}: 'image_path' must be a string")
        return cls(
            page_index=page_index,
            image_width=image_width,
            image_height=image_height,
            items=items,
            rotation=rotation,
            image_path=image_path,
        )


@dataclass(slots=True)
class OcrDocument:
    """A complete OCR result for one PDF."""

    source_pdf: str
    engine: str
    pages: list[OcrPage]
    engine_version: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate page ordering and span geometry."""
        if not self.pages:
            raise FormatError("document: at least one page is required")
        ordered = sorted(self.pages, key=lambda page: page.page_index)
        indices = [page.page_index for page in ordered]
        if indices != list(range(len(ordered))):
            raise FormatError(
                f"document: page_index values must be contiguous from 0, got {indices}"
            )
        self.pages = ordered
        for page in self.pages:
            for index, item in enumerate(page.items):
                item.validate(f"page {page.page_index}.items[{index}]")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON representation of this document."""
        data: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "source_pdf": self.source_pdf,
            "engine": self.engine,
        }
        if self.engine_version is not None:
            data["engine_version"] = self.engine_version
        for key, value in self.metadata.items():
            if key not in RESERVED_KEYS:
                data[key] = value
        data["pages"] = [page.to_dict() for page in self.pages]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OcrDocument":
        """Build and validate a document from a JSON mapping."""
        if not isinstance(data, Mapping):
            raise FormatError("document: expected an object")
        source_pdf = data.get("source_pdf")
        engine = data.get("engine")
        if not isinstance(source_pdf, str) or not source_pdf:
            raise FormatError("document: 'source_pdf' must be a non-empty string")
        if not isinstance(engine, str) or not engine:
            raise FormatError("document: 'engine' must be a non-empty string")
        raw_pages = data.get("pages")
        if not isinstance(raw_pages, list):
            raise FormatError("document: 'pages' must be a list")
        pages = [
            OcrPage.from_dict(page, f"pages[{index}]")
            for index, page in enumerate(raw_pages)
        ]
        engine_version = data.get("engine_version")
        if engine_version is not None and not isinstance(engine_version, str):
            raise FormatError("document: 'engine_version' must be a string")
        metadata = {
            key: value for key, value in data.items() if key not in RESERVED_KEYS
        }
        document = cls(
            source_pdf=source_pdf,
            engine=engine,
            pages=pages,
            engine_version=engine_version,
            metadata=metadata,
        )
        document.validate()
        return document

    def item_count(self) -> int:
        """Return the number of spans across all pages."""
        return sum(len(page.items) for page in self.pages)

    def char_count(self) -> int:
        """Return the number of non-whitespace characters across all spans."""
        return sum(
            len("".join(item.text.split()))
            for page in self.pages
            for item in page.items
        )


def _require_number(data: Mapping[str, Any], key: str, context: str) -> float:
    """Read a finite float from a mapping."""
    try:
        value = float(data[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise FormatError(f"{context}: '{key}' must be a number") from exc
    if not math.isfinite(value):
        raise FormatError(f"{context}: '{key}' must be finite")
    return value


def _optional_number(
    data: Mapping[str, Any], key: str, context: str
) -> float | None:
    """Read an optional finite float from a mapping."""
    if key not in data or data[key] is None:
        return None
    return _require_number(data, key, context)


def load_document(path: Path) -> OcrDocument:
    """Load an OCR JSON document from disk.

    Parameters
    ----------
    path : Path
        Path to the OCR JSON file.

    Returns
    -------
    OcrDocument
        Validated document.
    """
    if not path.is_file():
        raise FormatError(f"OCR JSON not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FormatError(f"invalid JSON in {path}: {exc}") from exc
    return OcrDocument.from_dict(data)


def save_document(path: Path, document: OcrDocument) -> None:
    """Validate and write an OCR JSON document atomically.

    Parameters
    ----------
    path : Path
        Destination path.
    document : OcrDocument
        Document to serialize.
    """
    document.validate()
    write_json_atomic(path, document.to_dict())


def write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON to ``path`` via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temp_name, path)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
