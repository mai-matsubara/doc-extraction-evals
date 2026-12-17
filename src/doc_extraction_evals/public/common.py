"""Helpers shared by the public-data importers."""

from __future__ import annotations

import io
import time

from PIL import Image

FIXED_DATE = time.strptime("2026-01-01", "%Y-%m-%d")  # keeps image PDFs byte-stable

TSV_HEADER = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
)


def image_to_pdf(img: Image.Image) -> bytes:
    """A one-page, image-only PDF at 72 dpi, so one pixel is one point."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PDF", resolution=72, creationDate=FIXED_DATE, modDate=FIXED_DATE)
    return buf.getvalue()


def words_to_tsv(lines: list[list[tuple[str, tuple[float, float, float, float]]]], scale: float):
    """Tesseract-format TSV from words grouped in lines.

    Boxes are (left, top, right, bottom) in image pixels; ``scale`` converts
    them to the pixel grid the TSV claims (see ``ocr.page_text_from_tsv``).
    """
    rows = [TSV_HEADER]
    for li, line in enumerate(lines, start=1):
        for wi, (text, (x0, y0, x1, y1)) in enumerate(line, start=1):
            text = text.replace("\t", " ").strip()
            if not text:
                continue
            rows.append(
                "\t".join(
                    str(v)
                    for v in (
                        5,
                        1,
                        1,
                        1,
                        li,
                        wi,
                        round(x0 * scale),
                        round(y0 * scale),
                        max(1, round((x1 - x0) * scale)),
                        max(1, round((y1 - y0) * scale)),
                        100,
                        text,
                    )
                )
            )
    return "\n".join(rows) + "\n"
