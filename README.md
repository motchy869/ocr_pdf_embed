# Transparent Text Embedding Tool for Scanned PDFs

This tool runs OCR on PDFs made of scanned images and overlays the recognized
text as **invisible text** (PDF text rendering mode 3), producing PDFs that can
be searched and copied from. The production implementation is the Python
package `ocr_embed` under `src/`.

## 1. Overview

Processing is split into two stages.

```mermaid
flowchart LR
    A[PDF] -->|extract| B[OCR JSON]
    A -->|embed| C[searchable PDF]
    B -->|embed| C
    C -->|verify| D[verification report]
```

| Command | Description |
| --- | --- |
| `extract` | Runs OCR and writes the text and bounding boxes to JSON |
| `embed` | Embeds a transparent text layer using the OCR JSON and the source PDF |
| `all` | Runs `extract` followed by `embed` |
| `verify` | Checks that the appearance is unchanged, and that text extraction and search work |

`embed` needs only the OCR JSON and the source PDF; it does not depend on the
rendered images. Because the intermediate JSON can be saved and reused, OCR and
embedding can run in different environments.

## 2. Supported Engines

| Engine | Method | Boxes | Use case |
| --- | --- | --- | --- |
| `tesseract` | Local OCR | Line-level | Offline, free |
| `deepseek` | DeepSeek OCR API | Grounding boxes (block-level, 0–1000 normalized) | High accuracy, tables, multiple languages |

## 3. Requirements

- Python 3.10 or later
- [PyMuPDF](https://pymupdf.readthedocs.io/) (`pymupdf`)
- FontTools (`fonttools`; subsets the embedded CJK font)
- Tesseract 5 (only for the `tesseract` engine; `jpn.traineddata` is required)
- `requests` (only for the `deepseek` engine)

The pip and conda commands below work in both bash (Linux) and PowerShell
(Windows). The `apt` command is the Ubuntu/Debian-only alternative.

```bash
# Package itself (includes PyMuPDF)
python -m pip install -e src

# Also install the DeepSeek engine
python -m pip install -e "src[deepseek]"

# Tesseract (conda-forge example, includes the jpn data)
conda install -c conda-forge tesseract

# Ubuntu/Debian alternative (includes the Japanese language data)
sudo apt install tesseract-ocr tesseract-ocr-jpn
```

When the package is installed with `pip install -e src`, `python -m ocr_embed`
works from the repository root in every terminal. Without installing it,
export the path once per shell session (`export PYTHONPATH=src`; in PowerShell,
`$env:PYTHONPATH = "src"`) or prefix each command with `PYTHONPATH=src`. The
prefix applies only to that command.

## 4. Quick Start

Run the commands from the repository root. The default `./work` and `./out`
directories are created relative to the current directory. The examples assume
the editable install above; if you skipped it, use the `PYTHONPATH=src` setup
described in Section 3.

### 4.1. Full run with Tesseract

```bash
python -m ocr_embed all --input-pdf path-to-the.pdf
```

### 4.2. Full run with DeepSeek (API key from an environment variable)

Set `DEEPSEEK_API_KEY` in the current terminal, then run the command from the
repository root. The key is kept in memory and is not written to the repository.

#### Linux (bash)

```bash
# Read the key without echoing it (do not save it in chats or the repository)
printf "DeepSeek API key: "
read -r -s DEEPSEEK_API_KEY
printf "\n"
export DEEPSEEK_API_KEY

python -m ocr_embed all --engine deepseek --ocr-purpose rich_layout_recognition --input-pdf path-to-the.pdf
```

#### Windows (PowerShell)

```pwsh
# Read the key without echoing it (do not save it in chats or the repository)
$secure = Read-Host "DeepSeek API key" -AsSecureString
$env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new("", $secure).Password

python -m ocr_embed all --engine deepseek --ocr-purpose rich_layout_recognition --input-pdf path-to-the.pdf
```

`export` applies only to the current terminal session. For non-interactive
runs, `--api-key-file` avoids the environment variable; on Linux, create the
file with mode `600` (for example, `chmod 600 ~/.deepseek_api_key_ocr`).

## 5. Command Reference

### 5.1. `extract`

```text
ocr-embed extract --input-pdf PATH [--engine tesseract|deepseek] [options]

Common:
  --input-pdf PATH      Input PDF (required)
  --json PATH           OCR JSON (default: <work-dir>/<input-stem>.ocr.json)
  --work-dir PATH       Output directory for page images and JSON (default: ./work)

Tesseract:
  --dpi INT             OCR resolution (default: 300)
  --lang STR            Language (default: jpn)
  --psm INT             Page segmentation mode (default: 3)
  --min-conf FLOAT      Minimum confidence for a line
  --tesseract PATH      tesseract executable
  --tessdata-dir PATH   tessdata directory

DeepSeek:
  --api-base URL        API base URL (default: https://api.deepseek.com)
  --api-key-env NAME    Environment variable holding the API key (default: DEEPSEEK_API_KEY)
  --api-key-file PATH   Key file
  --api-key STR         API key (not recommended; may be left in shell history)
  --ocr-purpose P       text_recognition / rich_layout_recognition
  --ocr-response PATH   Replay a saved response (no API key needed)
  --save-response PATH  Save the raw response here
  --bands N             Split the page into N horizontal bands (default: 1)
  --band-dpi INT        Resolution of band images (default: 200)
  --band-overlap INT    Overlap between adjacent bands (default: 40 px)
  --retries INT         Retries for transient API failures (default: 3)
  --timeout FLOAT       API read timeout in seconds (default: 240)
```

### 5.2. `embed`

```text
ocr-embed embed --input-pdf PATH --json PATH [options]

  --output-pdf PATH     Output PDF (default: <output-dir>/<input-stem>_searchable.pdf)
  --output-dir PATH     Output directory (default: ./out)
  --debug               Draw visible red text instead of invisible text (for position checks)
  --baseline-ratio F    Baseline position (default: 0.85)
  --font-scale F        Font size multiplier (default: 1.0)
  --min-scale F         Lower bound of the horizontal scale (default: 0.2)
  --max-scale F         Upper bound of the horizontal scale (default: 5.0)
  --max-font-size PT    Font size cap (default: 30; 0 means unlimited)
  --font-file PATH      Embedded font (default: bundled CJK font)
  --force               Overwrite an existing output PDF
```

### 5.3. `all`

Accepts the options of both `extract` and `embed`.

```bash
python -m ocr_embed all --input-pdf input.pdf --engine deepseek --bands 3
```

### 5.4. `verify`

```text
ocr-embed verify --source-pdf PATH --searchable-pdf PATH --ocr-json PATH [options]

  --report-json PATH    Report output path (default: <searchable-stem>.verify.json)
  --dpi INT             Comparison resolution (default: 100)
  --pixel-tolerance F   Allowed fraction of differing pixels (default: 0.002)
  --num-search-terms N  Number of search terms per page (default: 5)
```

Exit codes are `0` (OK), `2` (verification failed), and `1` (runtime error).

### 5.5. Large PDFs (chunked DeepSeek OCR)

The `ocr-embed` commands send the whole PDF to the DeepSeek API. For large
books, `scripts/ocr_book.py` splits the PDF into page chunks, OCRs them with
resumable progress, repairs pages that hit the output limit or come back with an
empty response by re-OCRing them in horizontal bands, and merges the chunk
JSONs:

```bash
python scripts/ocr_book.py \
  --input-pdf work/book.pdf \
  --chunk-size 5 \
  --embed \
  --verify
```

Intermediate chunks, OCR JSONs, and raw responses are written under
`work/<input-stem>/`; the searchable PDF and verification report are written
under `out/`. Use `--max-chunks N` to process the book in batches,
`--merge-only` to merge existing chunk JSONs, and `--force` to re-OCR or
overwrite. Truncated pages are repaired with `--fallback-bands` horizontal
bands (default: 4); increase it if a page still hits the output limit. Pages
whose API response text is empty are repaired the same way, and so are pages
the model answered with an image reference only (no text spans), unless the
scan is nearly blank. The single-page fallback is retried up to `--retries`
times (default: 3) when it also returns no text. The script uses
`~/.deepseek_api_key_ocr` when it exists; otherwise it falls back to the
`DEEPSEEK_API_KEY` environment variable.

## 6. DeepSeek OCR API

- Endpoint: `POST https://api.deepseek.com/v1/tools/ocr`
- Request: `multipart/form-data` with `file` and `purpose`
  (`text_recognition` / `rich_layout_recognition`).
- Boxes in the response use the form
  `<｜ref｜>text<｜/ref｜><｜box｜>[[x1,y1,x2,y2]]<｜/box｜>`, with coordinates
  normalized to 0–1000 from the top-left origin. (The real API uses
  full-width vertical bars, and the text follows `</box>`.)
- A table region may come back as a single box with an HTML table. This
  implementation splits the HTML into rows and cells and distributes them
  proportionally within the table box (an approximation).
- On dense pages, `--bands 3` splits the page into horizontal bands, which makes
  output-length truncation less likely.
- A warning is emitted when the response `finish_reason` is `length`.
- An empty `text` field with `finish_reason=stop` also occurs occasionally;
  `scripts/ocr_book.py` treats such pages as failed and re-OCRs them.

The API key is read from the `DEEPSEEK_API_KEY` environment variable (change it
with `--api-key-env`). `--api-key-file` is also available. The key is never
written to logs or JSON. See Section 4.2 for Linux and Windows setup examples.

## 7. OCR JSON Schema

```json
{
  "schema_version": "1.0",
  "source_pdf": "C:/.../input.pdf",
  "engine": "tesseract",
  "engine_version": "tesseract 5.5.5",
  "dpi": 300,
  "pages": [
    {
      "page_index": 0,
      "rotation": 180,
      "image_width": 3507,
      "image_height": 2479,
      "items": [
        {"text": "確認書", "x": 1020, "y": 240, "width": 440, "height": 95, "conf": 88.5}
      ]
    }
  ]
}
```

- `items[].x/y/width/height` are pixel coordinates in the OCR image (top-left
  origin).
- DeepSeek's normalized coordinates are recorded with
  `image_width = image_height = 1000`.
- `page_index` must be contiguous starting from 0.
- `embed` validates the schema and fails with an explanatory message when it is
  invalid.

## 8. How It Works

- Before embedding, `Page.remove_rotation()` normalizes `/Rotate` so display
  coordinates can be used as-is (the visual appearance is preserved).
- Pixel-to-PDF-point conversion is as follows, where $W_{\mathrm{pt}}$ and
  $H_{\mathrm{pt}}$ are the page dimensions and $W_{\mathrm{px}}$ and
  $H_{\mathrm{px}}$ are the image dimensions.

$$
x_{\mathrm{pt}} = x_{\mathrm{px}} \cdot \frac{W_{\mathrm{pt}}}{W_{\mathrm{px}}}, \qquad
y_{\mathrm{pt}} = y_{\mathrm{px}} \cdot \frac{H_{\mathrm{pt}}}{H_{\mathrm{px}}}
$$

- Single-line spans derive the font size from the line box height, place the
  baseline at top + height × 0.85, and fit the horizontal extent to the box
  width with a `morph` matrix.
- Multi-line blocks (DeepSeek `rich_layout_recognition` returns paragraph-level
  boxes) are reflowed: the font size and line count are estimated from the box
  width and height, the text is wrapped at the box width, and each line gets
  its own baseline. `--max-font-size` caps extremely tall boxes.
- Compatibility ideographs in the font's `/ToUnicode` CMap are normalized to
  their canonical forms so that text extraction and search work.
- Unicode subscript and superscript digits are embedded as ASCII digits so
  formula-heavy pages remain searchable.
- The embedded font is subset, and the PDF is saved atomically (temporary file,
  then rename).

## 9. Directory Layout

```text
.
├── docs/             # reference material
├── experiment/       # verification, comparison, and measurement data
├── out/              # generated searchable PDFs (default)
├── src/              # production implementation (ocr_embed package)
│   ├── pyproject.toml
│   ├── ocr_embed/
│   └── tests/
└── work/             # OCR JSON and page images (default)
```

## 10. Development

```bash
python -m unittest discover -s src/tests -t src -v
```

Main modules:

| Module | Role |
| --- | --- |
| `ocr_embed/models.py` | Schema, validation, and JSON I/O |
| `ocr_embed/engines/tesseract.py` | Tesseract engine |
| `ocr_embed/engines/deepseek.py` | DeepSeek engine (API, band splitting, retries) |
| `ocr_embed/engines/deepseek_parsing.py` | Token, table, and duplicate parsing |
| `ocr_embed/embedding.py` | Transparent text embedding |
| `ocr_embed/verification.py` | Verification |
| `ocr_embed/cli.py` | Subcommand CLI |
| `scripts/ocr_book.py` | Chunked OCR workflow for large PDFs |

## 11. Limitations and Caveats

- DeepSeek table cell boxes are proportional approximations. If exact per-cell
  boxes are required, additional processing is needed, such as cropping each
  table region and re-running recognition on it.
- For paragraph-level DeepSeek boxes, line breaks are estimated from the box
  width and height. With `--debug`, the red overlay may therefore not match the
  scanned text line for line.
- Pages with many tiny characters, such as maps, are affected by the OCR output
  length limit.
- The DeepSeek API limits are 100 MiB / 1,000 pages / 180 seconds. Pay attention
  to usage fees and rate limits.
- PyMuPDF is licensed under AGPLv3. Check the license terms before
  redistributing or using it commercially.
