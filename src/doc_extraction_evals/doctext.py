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


# Loose matching tolerates what OCR does to letters and punctuation, never to digits.
LOOSE_MIN_CHARS = 4
LOOSE_LETTER_ERRORS = 0.1  # share of the compared characters that may be edited (rounded down)


def _alnum_with_map(s: str) -> tuple[str, list[int]]:
    """Casefolded letters and digits of ``s`` and, per output char, its index in ``s``."""
    chars, index = [], []
    for i, ch in enumerate(s):
        for c in unicodedata.normalize("NFKC", ch).casefold():
            if c.isalnum():
                chars.append(c)
                index.append(i)
    return "".join(chars), index


_NUMBER = re.compile(r"\d+(?:[.,']\d+)*")


def _numbers(s: str) -> list[str]:
    """The digits of each number in ``s``; separators inside a number are dropped."""
    return [re.sub(r"\D", "", m[0]) for m in _NUMBER.finditer(unicodedata.normalize("NFKC", s))]


def _edit_distance(a: str, b: str, limit: int) -> int:
    """Levenshtein distance, or ``limit + 1`` as soon as it must exceed ``limit``."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        if min(cur) > limit:
            return limit + 1
        prev = cur
    return prev[-1]


def find_quote_loose(page: PageText, quote: str) -> list[tuple[int, int]]:
    """Spans of ``page.text`` that match ``quote`` up to OCR noise in letters.

    Only letters and digits are compared (punctuation, symbols and spaces are
    ignored). The digits must be the same and in the same order, with no other
    digit in between, grouped into the same numbers ("11,72" does not match
    "1 172"); letters may differ in up to ``LOOSE_LETTER_ERRORS`` of the
    compared characters. A quote whose digits OCR misread is not matched, so a
    value that cannot be checked against the page still goes to review.
    """
    needle, _ = _alnum_with_map(quote)
    if len(needle) < LOOSE_MIN_CHARS:
        return []
    hay, index = _alnum_with_map(page.text)
    limit = int(LOOSE_LETTER_ERRORS * len(needle))
    digits = [c for c in needle if c.isdigit()]
    quote_numbers = _numbers(quote)
    dpos = [i for i, c in enumerate(hay) if c.isdigit()]
    ranges: list[tuple[int, int, int, int]] = []  # start in [s0, s1], end in [e0, e1]
    if digits:
        d = len(digits)
        for k in range(len(dpos) - d + 1):
            if [hay[i] for i in dpos[k : k + d]] != digits:
                continue
            first, last = dpos[k], dpos[k + d - 1]
            lo = dpos[k - 1] + 1 if k > 0 else 0
            hi = dpos[k + d] if k + d < len(dpos) else len(hay)
            ranges.append(
                (max(lo, first - len(needle)), first, last + 1, min(hi, last + 1 + len(needle)))
            )
    else:
        ranges.append((0, len(hay), 0, len(hay)))
    spans = []
    for s0, s1, e0, e1 in ranges:
        best = None
        for start in range(s0, s1 + 1):
            for end in range(
                max(e0, start + len(needle) - limit), min(e1, start + len(needle) + limit) + 1
            ):
                window = hay[start:end]
                if not digits and any(c.isdigit() for c in window):
                    continue
                dist = _edit_distance(window, needle, limit)
                if dist > limit or (best is not None and dist >= best[0]):
                    continue
                if _numbers(page.text[index[start] : index[end - 1] + 1]) == quote_numbers:
                    best = (dist, start, end)
        if best:
            _, start, end = best
            spans.append((index[start], index[end - 1] + 1))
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
