"""Local Tesseract OCR engine."""

from __future__ import annotations

import csv
import io
import logging
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from ocr_embed.config import DEFAULT_DPI, DEFAULT_LANG, DEFAULT_MIN_CONF, DEFAULT_PSM
from ocr_embed.errors import EngineError
from ocr_embed.models import OcrDocument, OcrItem, OcrPage

LOGGER = logging.getLogger(__name__)

LEVEL_LINE = 4
LEVEL_WORD = 5


@dataclass(slots=True)
class TesseractOptions:
    """Options for :class:`TesseractEngine`."""

    dpi: int = DEFAULT_DPI
    lang: str = DEFAULT_LANG
    psm: int = DEFAULT_PSM
    min_conf: float = DEFAULT_MIN_CONF
    executable: Path | None = None
    tessdata_dir: Path | None = None


class TesseractEngine:
    """OCR engine backed by a local Tesseract executable."""

    name = "tesseract"

    def __init__(self, options: TesseractOptions | None = None) -> None:
        self.options = options or TesseractOptions()

    def extract(self, input_pdf: Path, pages_dir: Path) -> OcrDocument:
        """Render the PDF, run Tesseract per page and return the document."""
        options = self.options
        exe = find_tesseract(options.executable)
        data_dir = find_tessdata_dir(exe, options.tessdata_dir)
        version = get_tesseract_version(exe, data_dir)

        pages_dir.mkdir(parents=True, exist_ok=True)
        pages: list[OcrPage] = []
        with pymupdf.open(input_pdf) as doc:
            for index in range(doc.page_count):
                page = doc[index]
                pix = page.get_pixmap(dpi=options.dpi)
                image_path = pages_dir / f"page_{index:03d}.png"
                pix.save(image_path)
                started = time.perf_counter()
                tsv = run_tesseract(
                    exe,
                    image_path,
                    lang=options.lang,
                    psm=options.psm,
                    dpi=options.dpi,
                    tessdata_dir=data_dir,
                )
                items = parse_tsv(tsv, options.min_conf)
                elapsed = time.perf_counter() - started
                LOGGER.info(
                    "page %d: %d lines, %d chars (%.1fs)",
                    index + 1,
                    len(items),
                    sum(len(item.text) for item in items),
                    elapsed,
                )
                pages.append(
                    OcrPage(
                        page_index=index,
                        image_width=pix.width,
                        image_height=pix.height,
                        items=items,
                        rotation=page.rotation,
                        image_path=image_path.name,
                    )
                )

        return OcrDocument(
            source_pdf=str(input_pdf.resolve()),
            engine=self.name,
            engine_version=version,
            pages=pages,
            metadata={"dpi": options.dpi, "lang": options.lang, "psm": options.psm},
        )


def find_tesseract(explicit: Path | None) -> Path:
    """Locate the Tesseract executable.

    Parameters
    ----------
    explicit : Path | None
        User-specified executable, or ``None`` for automatic discovery.

    Returns
    -------
    Path
        Path to the Tesseract executable.
    """
    if explicit is not None:
        if not explicit.is_file():
            raise EngineError(f"Tesseract executable not found: {explicit}")
        return explicit
    found = shutil.which("tesseract")
    if found:
        return Path(found)
    candidate = Path(sys.prefix) / "Library" / "bin" / "tesseract.exe"
    if candidate.is_file():
        return candidate
    raise EngineError(
        "Tesseract was not found. Install it (e.g. conda-forge) or pass --tesseract."
    )


def find_tessdata_dir(exe: Path, explicit: Path | None) -> Path | None:
    """Locate the ``tessdata`` directory that contains language files."""
    if explicit is not None:
        if not explicit.is_dir():
            raise EngineError(f"tessdata directory not found: {explicit}")
        return explicit
    candidates = [
        exe.resolve().parents[2] / "share" / "tessdata",
        Path(sys.prefix) / "share" / "tessdata",
    ]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.traineddata")):
            return candidate
    return None


def _build_env(tessdata_dir: Path | None) -> dict[str, str]:
    """Return the process environment with ``TESSDATA_PREFIX`` applied."""
    env = dict(os.environ)
    if tessdata_dir is not None:
        env["TESSDATA_PREFIX"] = str(tessdata_dir)
    return env


def get_tesseract_version(exe: Path, tessdata_dir: Path | None) -> str:
    """Return the first line of ``tesseract --version``."""
    proc = subprocess.run(
        [str(exe), "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        env=_build_env(tessdata_dir),
    )
    if proc.stdout:
        return proc.stdout.splitlines()[0].strip()
    return "unknown"


def run_tesseract(
    exe: Path,
    image_path: Path,
    *,
    lang: str,
    psm: int,
    dpi: int,
    tessdata_dir: Path | None,
) -> str:
    """Run Tesseract on one image and return the TSV output."""
    cmd = [
        str(exe),
        str(image_path),
        "stdout",
        "-l",
        lang,
        "--psm",
        str(psm),
        "--dpi",
        str(dpi),
        "tsv",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        env=_build_env(tessdata_dir),
    )
    if proc.returncode != 0:
        raise EngineError(
            f"Tesseract failed on {image_path} (exit {proc.returncode}): "
            f"{proc.stderr.strip()}"
        )
    return proc.stdout


def _needs_space(left: str, right: str) -> bool:
    """Return True when two adjacent word tokens require an ASCII space."""
    if not left or not right:
        return False
    return (
        left[-1].isascii()
        and left[-1].isalnum()
        and right[0].isascii()
        and right[0].isalnum()
    )


def join_words(words: list[str]) -> str:
    """Join Tesseract word tokens using the CJK-aware spacing rule."""
    result = ""
    for word in words:
        if not result:
            result = word
        elif _needs_space(result, word):
            result += " " + word
        else:
            result += word
    return result


def parse_tsv(tsv_text: str, min_conf: float) -> list[OcrItem]:
    """Convert Tesseract TSV output into line-level OCR items."""
    reader = csv.reader(io.StringIO(tsv_text), delimiter="\t", quoting=csv.QUOTE_NONE)
    header = next(reader, None)
    if header is None or len(header) < 12:
        return []

    lines: dict[tuple[int, int, int], dict[str, Any]] = {}
    for row in reader:
        if len(row) < 12:
            continue
        try:
            level = int(row[0])
            key = (int(row[2]), int(row[3]), int(row[4]))
        except ValueError:
            continue
        if level == LEVEL_LINE:
            entry = lines.setdefault(
                key, {"bbox": None, "conf": -1.0, "words": [], "word_confs": []}
            )
            entry["bbox"] = (int(row[6]), int(row[7]), int(row[8]), int(row[9]))
            try:
                entry["conf"] = float(row[10])
            except ValueError:
                entry["conf"] = -1.0
        elif level == LEVEL_WORD:
            text = row[11].strip()
            if not text:
                continue
            entry = lines.setdefault(
                key, {"bbox": None, "conf": -1.0, "words": [], "word_confs": []}
            )
            entry["words"].append((int(row[5]), text))
            try:
                entry["word_confs"].append(float(row[10]))
            except ValueError:
                pass

    items: list[OcrItem] = []
    for entry in lines.values():
        bbox = entry["bbox"]
        if bbox is None:
            continue
        left, top, width, height = bbox
        if width <= 0 or height <= 0:
            continue
        text = join_words([word for _, word in sorted(entry["words"])])
        if not text:
            continue
        conf = entry["conf"]
        if conf < 0 and entry["word_confs"]:
            conf = sum(entry["word_confs"]) / len(entry["word_confs"])
        if conf < min_conf:
            continue
        items.append(
            OcrItem(
                text=text,
                x=float(left),
                y=float(top),
                width=float(width),
                height=float(height),
                conf=round(conf, 2),
            )
        )
    return items
