"""Allow ``python -m ocr_embed`` execution."""

from __future__ import annotations

from ocr_embed.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
