"""Page text with character positions, and finding a quote on a page (ADR-0004).

``PageText`` is the one representation the evidence checks use: a string plus a
bounding box per character. PDFs with a text layer fill it with pypdfium2; OCR
output (Tesseract word boxes) can fill it the same way, which keeps the checks
independent of how the text was obtained.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium

Box = tuple[float, float, float, float]


@dataclass
class PageText:
    text: str
    boxes: list[Box | None]  # one per character of ``text``; None for generated chars

    def span_box(self, start: int, end: int) -> Box | None:
        boxes = [b for b in self.boxes[start:end] if b is not None]
        if not boxes:
            return None
        return (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        )


def pdf_pages(source: str | Path | bytes) -> list[PageText]:
    """Text and character boxes of every page of a PDF (no OCR)."""
    pdf = pdfium.PdfDocument(source)
    try:
        out = []
        for page in pdf:
            tp = page.get_textpage()
            text = tp.get_text_range()
            boxes: list[Box | None] = []
            for i in range(len(text)):
                try:
                    box = tp.get_charbox(i)
                except Exception:  # noqa: BLE001 - generated characters (line breaks) have no box
                    box = None
                boxes.append(box if box and box[2] > box[0] else None)
            out.append(PageText(text, boxes))
        return out
    finally:
        pdf.close()


def _squash_with_map(s: str) -> tuple[str, list[int]]:
    """Casefolded, whitespace-free form of ``s`` and, per output char, its index in ``s``."""
    chars, index = [], []
    for i, ch in enumerate(s):
        for c in unicodedata.normalize("NFKC", ch).casefold():
            if not c.isspace():
                chars.append(c)
                index.append(i)
    return "".join(chars), index


def find_quote(page: PageText, quote: str) -> list[tuple[int, int]]:
    """Character spans of ``page.text`` matching ``quote``, ignoring case and whitespace."""
    needle, _ = _squash_with_map(quote)
    if not needle:
        return []
    hay, index = _squash_with_map(page.text)
    spans = []
    for m in re.finditer(re.escape(needle), hay):
        spans.append((index[m.start()], index[m.end() - 1] + 1))
    return spans


def overlap_ratio(a: Box, b: Box) -> float:
    """Intersection area divided by the area of the smaller box.

    1.0 when one box contains the other. Glyph boxes from the PDF are tighter
    than the line boxes the generator records, so dividing by the gold area
    alone would fail single-character values such as a quantity of "1".
    """
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return (ix * iy) / smaller if smaller > 0 else 0.0
