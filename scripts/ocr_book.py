"""Chunked DeepSeek OCR workflow for large scanned PDFs.

The script splits a PDF into page chunks, OCRs each chunk with the DeepSeek
engine, repairs pages that hit ``finish_reason=length`` or that came back with
an empty response by re-OCRing them in horizontal bands, and merges the chunk
JSONs into one OCR document. It can optionally embed the invisible text layer
and run verification.

The workflow is resumable: chunks with an existing, page-count-valid OCR JSON
are skipped unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ocr_embed.config import (
    DEFAULT_API_BASE,
    DEFAULT_API_KEY_ENV,
    DEFAULT_BAND_DPI,
    DEFAULT_BAND_OVERLAP,
    DEFAULT_BANDS,
    DEFAULT_RETRIES,
    DEFAULT_TIMEOUT,
)
from ocr_embed.engines.deepseek import DeepSeekEngine, DeepSeekOptions
from ocr_embed.models import OcrDocument, OcrItem, load_document, save_document
from ocr_embed.pipeline import run_embed, run_extract
from ocr_embed.verification import VerifyOptions, verify_documents

LOGGER = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 5
DEFAULT_FALLBACK_BANDS = 4
DEFAULT_PURPOSE = "rich_layout_recognition"
DEFAULT_KEY_FILE = Path.home() / ".deepseek_api_key_ocr"
DEDUPE_TOLERANCE = 2.0
BLANK_PAGE_INK_RATIO = 0.01


@dataclass(frozen=True, slots=True)
class BookPaths:
    """Filesystem layout for one chunked OCR run."""

    input_pdf: Path
    work_dir: Path
    chunks_dir: Path
    json_dir: Path
    responses_dir: Path
    fallback_dir: Path
    merged_json: Path
    output_pdf: Path
    report_json: Path


@dataclass(frozen=True, slots=True)
class Chunk:
    """One page chunk and its half-open page range in the source PDF."""

    path: Path
    start: int
    end: int


def build_paths(
    input_pdf: Path,
    work_dir: Path | None,
    output_pdf: Path | None,
    report_json: Path | None,
) -> BookPaths:
    """Return the paths used by one run."""
    stem = input_pdf.stem
    root = (work_dir or Path.cwd() / "work" / stem).resolve()
    output = (
        output_pdf or Path.cwd() / "out" / f"{stem}_searchable.pdf"
    ).resolve()
    report = (report_json or output.with_suffix(".verify.json")).resolve()
    return BookPaths(
        input_pdf=input_pdf.resolve(),
        work_dir=root,
        chunks_dir=root / "chunks",
        json_dir=root / "json",
        responses_dir=root / "responses",
        fallback_dir=root / "fallback",
        merged_json=root / f"{stem}.ocr.json",
        output_pdf=output,
        report_json=report,
    )


def chunk_ranges(page_count: int, chunk_size: int) -> list[tuple[int, int]]:
    """Return ``(start, end)`` half-open page ranges for the PDF."""
    return [
        (start, min(start + chunk_size, page_count))
        for start in range(0, page_count, chunk_size)
    ]


def split_book(paths: BookPaths, chunk_size: int) -> list[Chunk]:
    """Split the source PDF into chunk PDFs and return their ranges."""
    paths.chunks_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[Chunk] = []
    with pymupdf.open(paths.input_pdf) as source:
        for start, end in chunk_ranges(source.page_count, chunk_size):
            path = paths.chunks_dir / f"p{start + 1:04d}-{end:04d}.pdf"
            if not path.exists():
                chunk = pymupdf.open()
                chunk.insert_pdf(source, from_page=start, to_page=end - 1)
                chunk.save(path, garbage=3, deflate=True)
                chunk.close()
            chunks.append(Chunk(path=path, start=start, end=end))
    return chunks


def chunk_json_path(paths: BookPaths, chunk: Chunk) -> Path:
    """Return the OCR JSON path for a chunk."""
    return paths.json_dir / f"{chunk.path.stem}.ocr.json"


def chunk_response_path(paths: BookPaths, chunk: Chunk) -> Path:
    """Return the raw DeepSeek response path for a chunk."""
    return paths.responses_dir / f"{chunk.path.stem}.response.json"


def _response_truncated(path: Path) -> bool:
    """Return whether any response page has ``finish_reason=length``."""
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return any(
        str(page.get("finish_reason", "")).lower() == "length"
        for page in payload.get("pages", [])
        if isinstance(page, dict)
    )


def _truncated_page_indices(path: Path) -> list[int]:
    """Return the chunk-local page indices that hit the output limit."""
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [
        index
        for index, page in enumerate(payload.get("pages", []))
        if isinstance(page, dict)
        and str(page.get("finish_reason", "")).lower() == "length"
    ]


def _empty_page_indices(path: Path) -> list[int]:
    """Return chunk-local page indices whose response text is empty.

    The API occasionally answers a page with an empty string while reporting
    ``finish_reason=stop``. Such pages contain no OCR items, so they must be
    re-OCR'd just like truncated ones.
    """
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [
        index
        for index, page in enumerate(payload.get("pages", []))
        if isinstance(page, dict) and not str(page.get("text", "")).strip()
    ]


def _drop_contained_prefix_items(items: list[OcrItem]) -> list[OcrItem]:
    """Drop short items fully contained in a longer item with the same prefix.

    Band overlap can produce a first-line item and the full paragraph item at
    the same position. Keeping the shorter prefix duplicates the text.
    """
    normalized = ["".join(item.text.split()) for item in items]
    kept: list[OcrItem] = []
    for index, item in enumerate(items):
        dropped = False
        for other_index, other in enumerate(items):
            if index == other_index:
                continue
            if not normalized[index] or len(normalized[index]) >= len(
                normalized[other_index]
            ):
                continue
            if not normalized[other_index].startswith(normalized[index]):
                continue
            if (
                item.x >= other.x - DEDUPE_TOLERANCE
                and item.y >= other.y - DEDUPE_TOLERANCE
                and item.x + item.width
                <= other.x + other.width + DEDUPE_TOLERANCE
                and item.y + item.height
                <= other.y + other.height + DEDUPE_TOLERANCE
            ):
                dropped = True
                break
        if not dropped:
            kept.append(item)
    return kept


def _page_ink_ratio(path: Path, index: int, dpi: int = 36) -> float:
    """Return the fraction of dark pixels on one page.

    Nearly blank pages need no OCR retry when the model returns no text.
    """
    try:
        with pymupdf.open(path) as doc:
            pixmap = doc[index].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    except Exception:  # noqa: BLE001 - a render failure should not skip repair
        return 1.0
    samples = pixmap.samples
    if not samples:
        return 1.0
    return sum(1 for value in samples if value < 200) / len(samples)


def _repair_incomplete_pages(
    paths: BookPaths,
    chunk: Chunk,
    document: OcrDocument,
    args: argparse.Namespace,
) -> None:
    """Re-OCR truncated or empty chunk pages in horizontal bands.

    Truncated pages lose their tail because the model hit the output limit.
    Empty pages lose everything because the API returned an empty response.
    Pages the model answered with an image reference only also lose all text,
    so they are retried too unless the scan is nearly blank.
    """
    response = chunk_response_path(paths, chunk)
    reasons: dict[int, str] = {}
    for local_index in _truncated_page_indices(response):
        reasons.setdefault(local_index, "truncated")
    for local_index in _empty_page_indices(response):
        reasons.setdefault(local_index, "empty")
    for local_index, page in enumerate(document.pages):
        if any(item.text.strip() for item in page.items):
            continue
        if (
            _page_ink_ratio(chunk.path, local_index)
            < BLANK_PAGE_INK_RATIO
        ):
            continue
        reasons.setdefault(local_index, "no text items")
    if not reasons:
        return
    paths.fallback_dir.mkdir(parents=True, exist_ok=True)
    for local_index in sorted(reasons):
        reason = reasons[local_index]
        if local_index >= len(document.pages):
            LOGGER.warning(
                "%s: %s page %d is outside the OCR document",
                chunk.path.name,
                reason,
                local_index + 1,
            )
            continue
        page_number = chunk.start + local_index + 1
        stem = f"{chunk.path.stem}_p{page_number:04d}"
        page_pdf = paths.fallback_dir / f"{stem}.pdf"
        page_json = paths.fallback_dir / f"{stem}.ocr.json"
        response_base = paths.fallback_dir / f"{stem}.response.json"
        with pymupdf.open(chunk.path) as source:
            page_doc = pymupdf.open()
            page_doc.insert_pdf(
                source, from_page=local_index, to_page=local_index
            )
            page_doc.save(page_pdf, garbage=3, deflate=True)
            page_doc.close()
        LOGGER.info(
            "%s: re-OCR %s page %d with %d bands",
            chunk.path.name,
            reason,
            page_number,
            args.fallback_bands,
        )
        engine = DeepSeekEngine(
            DeepSeekOptions(
                api_base=args.api_base,
                api_key_env=args.api_key_env,
                api_key_file=args.api_key_file,
                purpose=args.purpose,
                bands=args.fallback_bands,
                band_dpi=args.band_dpi,
                band_overlap=args.band_overlap,
                save_response=response_base,
                retries=args.retries,
                timeout=args.timeout,
            )
        )
        attempts = max(1, args.retries)
        page_info = None
        for attempt in range(1, attempts + 1):
            run_extract(page_pdf, page_json, engine, paths.fallback_dir / "pages")
            fallback = load_document(page_json)
            if len(fallback.pages) != 1:
                LOGGER.warning(
                    "%s: fallback OCR returned %d pages, skipping",
                    page_pdf.name,
                    len(fallback.pages),
                )
                page_info = None
                break
            page_info = fallback.pages[0]
            if any(item.text.strip() for item in page_info.items):
                break
            if attempt < attempts:
                LOGGER.warning(
                    "%s: fallback OCR returned no text (attempt %d/%d)",
                    page_pdf.name,
                    attempt,
                    attempts,
                )
        if page_info is None:
            continue
        page_info.page_index = local_index
        page_info.items = _drop_contained_prefix_items(page_info.items)
        document.pages[local_index] = page_info
        for band_response in sorted(
            paths.fallback_dir.glob(f"{response_base.stem}_p000_b*.json")
        ):
            if _response_truncated(band_response):
                LOGGER.warning(
                    "%s: fallback band still truncated: %s",
                    page_pdf.name,
                    band_response.name,
                )
    save_document(chunk_json_path(paths, chunk), document)


def ocr_chunks(
    paths: BookPaths,
    chunks: list[Chunk],
    args: argparse.Namespace,
) -> None:
    """OCR chunks, skipping valid existing JSONs unless forced."""
    paths.json_dir.mkdir(parents=True, exist_ok=True)
    paths.responses_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    for index, chunk in enumerate(chunks, start=1):
        if args.max_chunks and done >= args.max_chunks:
            break
        target = chunk_json_path(paths, chunk)
        expected_pages = chunk.end - chunk.start
        if not args.force and target.is_file():
            try:
                document = load_document(target)
            except Exception:  # noqa: BLE001 - re-OCR invalid JSON
                document = None
            if document is not None and len(document.pages) == expected_pages:
                LOGGER.info(
                    "[%d/%d] skip %s", index, len(chunks), chunk.path.name
                )
                continue
            LOGGER.warning(
                "[%d/%d] invalid JSON, re-OCR %s",
                index,
                len(chunks),
                chunk.path.name,
            )
        LOGGER.info(
            "[%d/%d] OCR %s (pages %d-%d)",
            index,
            len(chunks),
            chunk.path.name,
            chunk.start + 1,
            chunk.end,
        )
        engine = DeepSeekEngine(
            DeepSeekOptions(
                api_base=args.api_base,
                api_key_env=args.api_key_env,
                api_key_file=args.api_key_file,
                purpose=args.purpose,
                bands=args.bands,
                band_dpi=args.band_dpi,
                band_overlap=args.band_overlap,
                save_response=chunk_response_path(paths, chunk),
                retries=args.retries,
                timeout=args.timeout,
            )
        )
        run_extract(chunk.path, target, engine, paths.work_dir / "pages")
        if args.bands == 1:
            document = load_document(target)
            _repair_incomplete_pages(paths, chunk, document, args)
        done += 1


def merge_chunks(
    paths: BookPaths,
    chunks: list[Chunk],
    chunk_size: int,
    purpose: str,
) -> None:
    """Merge chunk OCR JSONs into one document with page offsets."""
    pages = []
    engine_version: str | None = None
    for chunk in chunks:
        document = load_document(chunk_json_path(paths, chunk))
        if len(document.pages) != chunk.end - chunk.start:
            raise SystemExit(
                f"{chunk.path.name}: expected {chunk.end - chunk.start} pages, "
                f"got {len(document.pages)}"
            )
        if engine_version is None:
            engine_version = document.engine_version
        for page in document.pages:
            page.page_index += chunk.start
            pages.append(page)
    merged = OcrDocument(
        source_pdf=str(paths.input_pdf),
        engine="deepseek",
        engine_version=engine_version,
        pages=pages,
        metadata={
            "purpose": purpose,
            "coordinate_system": "normalized_1000",
            "chunk_size": chunk_size,
            "chunks": len(chunks),
        },
    )
    merged.validate()
    save_document(paths.merged_json, merged)
    LOGGER.info(
        "merged %d pages, %d items, %d chars -> %s",
        len(merged.pages),
        merged.item_count(),
        merged.char_count(),
        paths.merged_json,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Split a large scanned PDF, OCR it with DeepSeek in chunks, "
            "merge the OCR JSON, and optionally embed and verify the text layer."
        )
    )
    parser.add_argument("--input-pdf", type=Path, required=True)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="working directory (default: <cwd>/work/<input-stem>)",
    )
    parser.add_argument(
        "--output-pdf",
        type=Path,
        default=None,
        help="output PDF for --embed (default: <cwd>/out/<input-stem>_searchable.pdf)",
    )
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"pages per API request (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=0,
        help="OCR at most N new chunks (0 = all)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-OCR existing chunks and overwrite the output PDF",
    )
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument(
        "--embed",
        action="store_true",
        help="embed the invisible text layer after merging",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="embed (if needed) and verify after merging",
    )
    parser.add_argument(
        "--api-base",
        default=DEFAULT_API_BASE,
        help=f"DeepSeek API base URL (default: {DEFAULT_API_BASE})",
    )
    parser.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        help=f"API key environment variable (default: {DEFAULT_API_KEY_ENV})",
    )
    parser.add_argument(
        "--api-key-file",
        type=Path,
        default=None,
        help=(
            "API key file (default: ~/.deepseek_api_key_ocr if it exists, "
            "otherwise the environment variable)"
        ),
    )
    parser.add_argument(
        "--purpose",
        choices=("text_recognition", "rich_layout_recognition"),
        default=DEFAULT_PURPOSE,
        help=f"DeepSeek OCR purpose (default: {DEFAULT_PURPOSE})",
    )
    parser.add_argument(
        "--bands",
        type=int,
        default=DEFAULT_BANDS,
        help="horizontal bands per page for every request (default: 1)",
    )
    parser.add_argument(
        "--fallback-bands",
        type=int,
        default=DEFAULT_FALLBACK_BANDS,
        help=(
            "bands used to repair pages that hit finish_reason=length or "
            f"returned no text (default: {DEFAULT_FALLBACK_BANDS})"
        ),
    )
    parser.add_argument("--band-dpi", type=int, default=DEFAULT_BAND_DPI)
    parser.add_argument("--band-overlap", type=int, default=DEFAULT_BAND_OVERLAP)
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the chunked OCR workflow."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    if args.chunk_size < 1:
        parser.error("--chunk-size must be >= 1")
    if args.bands < 1:
        parser.error("--bands must be >= 1")
    if args.fallback_bands < 1:
        parser.error("--fallback-bands must be >= 1")
    input_pdf = args.input_pdf.resolve()
    if not input_pdf.is_file():
        parser.error(f"input PDF not found: {input_pdf}")
    if args.api_key_file is None and DEFAULT_KEY_FILE.is_file():
        args.api_key_file = DEFAULT_KEY_FILE
    paths = build_paths(
        input_pdf, args.work_dir, args.output_pdf, args.report_json
    )
    chunks = split_book(paths, args.chunk_size)
    LOGGER.info(
        "input: %s (%d pages, %d chunks of %d)",
        paths.input_pdf,
        sum(chunk.end - chunk.start for chunk in chunks),
        len(chunks),
        args.chunk_size,
    )
    if not args.merge_only:
        ocr_chunks(paths, chunks, args)
    missing = [
        chunk.path.name
        for chunk in chunks
        if not chunk_json_path(paths, chunk).is_file()
    ]
    if missing:
        LOGGER.info(
            "%d chunks have no OCR JSON yet; skipping merge (e.g. %s)",
            len(missing),
            ", ".join(missing[:5]),
        )
        return 0
    merge_chunks(paths, chunks, args.chunk_size, args.purpose)
    if args.embed or args.verify:
        run_embed(
            paths.input_pdf,
            paths.merged_json,
            paths.output_pdf,
            force=args.force,
        )
    if args.verify:
        document = load_document(paths.merged_json)
        ok = verify_documents(
            paths.input_pdf,
            paths.output_pdf,
            document,
            paths.report_json,
            VerifyOptions(),
        )
        return 0 if ok else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
