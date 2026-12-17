"""Page text from OCR (ADR-0009).

Scanned PDFs have no text layer. This module renders each page, runs the
Tesseract command line tool on it, and turns its word boxes (TSV output) into
the same :class:`~doc_extraction_evals.doctext.PageText` the evidence checks
use for born-digital PDFs.

Tesseract output is cached as one TSV file per page. The cache is what tests
and CI read: they never need Tesseract itself, and a run is repeatable even if
a different Tesseract version is installed later.
"""

from __future__ import annotations

import csv
import io
import shutil
import subprocess
import tempfile
from pathlib import Path

import pypdfium2 as pdfium

from doc_extraction_evals.doctext import Box, PageText

OCR_DPI = 300


class OcrUnavailable(RuntimeError):
    pass


def page_text_from_tsv(tsv: str, dpi: int, page_height_pt: float) -> PageText:
    """Build page text from Tesseract TSV.

    Words are regrouped into printed rows by position (see ``_rows``), joined
    with a space within a row and a newline between rows.
    Each word's box is split evenly across its characters, which is precise
    enough for the overlap check. Pixel boxes (origin top-left) are converted
    to PDF points (origin bottom-left).
    """
    scale = 72 / dpi
    rows = csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
    words: list[tuple[str, Box]] = []
    for r in rows:
        if r.get("level") != "5":
            continue
        word = (r.get("text") or "").strip()
        if not word:
            continue
        left, top = int(r["left"]), int(r["top"])
        width, height = int(r["width"]), int(r["height"])
        box = (
            left * scale,
            page_height_pt - (top + height) * scale,
            (left + width) * scale,
            page_height_pt - top * scale,
        )
        words.append((word, box))
    lines = _rows(words)

    text: list[str] = []
    boxes: list[Box | None] = []
    for li, line in enumerate(lines):
        if li:
            text.append("\n")
            boxes.append(None)
        for wi, (word, (x0, y0, x1, y1)) in enumerate(line):
            if wi:
                text.append(" ")
                boxes.append(None)
            step = (x1 - x0) / len(word)
            for ci, ch in enumerate(word):
                text.append(ch)
                boxes.append((x0 + ci * step, y0, x0 + (ci + 1) * step, y1))
    return PageText("".join(text), boxes)


def _rows(words: list[tuple[str, Box]]) -> list[list[tuple[str, Box]]]:
    """Group words into printed rows, top to bottom, each row left to right.

    Tesseract's own lines follow its block layout: on a table, each column can
    be a separate block, so one printed row comes out as several lines. Rows
    here are built from position instead. Going left to right, a word joins
    the row whose last word is level with it (middles within half a line
    height), so a row may drift slowly, as on a slightly tilted scan.
    """
    rows: list[list[tuple[str, Box]]] = []
    for word, box in sorted(words, key=lambda w: w[1][0]):  # left to right
        mid, height = (box[1] + box[3]) / 2, box[3] - box[1]
        best, best_gap = None, None
        for row in rows:
            _, last = row[-1]
            if last[2] > box[0] + 0.5 * height:
                continue  # that row already reaches past this word
            gap = abs(mid - (last[1] + last[3]) / 2)
            if gap <= 0.5 * min(height, last[3] - last[1]) and (best_gap is None or gap < best_gap):
                best, best_gap = row, gap
        if best is None:
            rows.append([(word, box)])
        else:
            best.append((word, box))
    rows.sort(key=lambda r: -sum((b[1] + b[3]) / 2 for _, b in r) / len(r))
    return [sorted(r, key=lambda w: w[1][0]) for r in rows]


def _tesseract(image_path: Path, lang: str) -> str:
    exe = shutil.which("tesseract")
    if exe is None:
        raise OcrUnavailable(
            "tesseract is not installed; install it or use a docset with cached OCR output"
        )
    done = subprocess.run(
        [exe, str(image_path), "stdout", "-l", lang, "--psm", "3", "tsv"],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


def ocr_pages(
    pdf_path: str | Path,
    cache_dir: str | Path | None = None,
    *,
    dpi: int = OCR_DPI,
    lang: str = "eng",
) -> list[PageText]:
    """OCR text of every page, read from ``cache_dir`` when present.

    The cache holds ``p<page>.tsv`` per page. Missing pages are OCR'd and
    written there, so the first run fills the cache and later runs reuse it.
    """
    pdf = pdfium.PdfDocument(pdf_path)
    cache = Path(cache_dir) if cache_dir else None
    out = []
    try:
        for i, page in enumerate(pdf, start=1):
            height = page.get_size()[1]
            cached = cache / f"p{i}.tsv" if cache else None
            if cached and cached.exists():
                tsv = cached.read_text()
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    img = Path(tmp) / "page.png"
                    page.render(scale=dpi / 72, grayscale=True).to_pil().save(img)
                    tsv = _tesseract(img, lang)
                if cached:
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    cached.write_text(tsv)
            out.append(page_text_from_tsv(tsv, dpi, height))
    finally:
        pdf.close()
    return out
