"""Scan-like copies of a document set (ADR-0009).

Each page is rendered to a grayscale image, tilted by a small angle, speckled,
blurred a little and JPEG-compressed, then saved as an image-only PDF. The copy
has no text layer, so reading it needs OCR or a model that reads images.

The output PDF keeps the page size in points (the image is saved at the DPI it
was rendered at), so gold boxes stay in the same coordinate system. They are
rotated with the page and replaced by the bounding box of the rotated corners.

Everything is seeded per document, so the same input gives the same bytes on
the same Pillow and libjpeg build. Doc ids stay the same as in the source set,
which lets a report compare one document's text and scanned versions.
"""

from __future__ import annotations

import io
import math
import random
import time
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFilter

from doc_extraction_evals.docset import DocSet, Evidence, GoldDoc, ManifestEntry, write_docset

DPI = 150
FIXED_DATE = time.strptime("2026-01-01", "%Y-%m-%d")  # Pillow writes struct_time as a PDF date
SCAN_TAG = "scanned"


def _rotate_box(box: tuple[float, float, float, float], angle_deg: float, cx: float, cy: float):
    """Bounding box of ``box`` rotated counterclockwise by ``angle_deg`` about (cx, cy).

    PDF coordinates have y pointing up, so a counterclockwise turn on screen is
    a positive angle here, the same direction Pillow's ``rotate`` uses.
    """
    a = math.radians(angle_deg)
    cos, sin = math.cos(a), math.sin(a)
    xs, ys = [], []
    for x, y in ((box[0], box[1]), (box[0], box[3]), (box[2], box[1]), (box[2], box[3])):
        dx, dy = x - cx, y - cy
        xs.append(cx + dx * cos - dy * sin)
        ys.append(cy + dx * sin + dy * cos)
    return (round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2))


def _degrade(img: Image.Image, rng: random.Random, angle: float) -> Image.Image:
    img = img.convert("L").rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(int(w * h / 2500)):  # dust specks
        x, y = rng.randrange(w), rng.randrange(h)
        draw.point((x, y), fill=rng.randrange(0, 140))
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    return img


def scan_pdf(data: bytes, rng: random.Random, dpi: int = DPI) -> tuple[bytes, list[float]]:
    """An image-only, scan-like copy of a PDF and the tilt applied to each page."""
    pdf = pdfium.PdfDocument(data)
    images, angles = [], []
    try:
        for page in pdf:
            angle = round(rng.uniform(-1.5, 1.5), 2)
            img = page.render(scale=dpi / 72, grayscale=True).to_pil()
            images.append(_degrade(img, rng, angle))
            angles.append(angle)
    finally:
        pdf.close()
    buf = io.BytesIO()
    quality = rng.choice([55, 65, 75])
    images[0].save(
        buf,
        "PDF",
        resolution=dpi,
        save_all=True,
        append_images=images[1:],
        quality=quality,
        creationDate=FIXED_DATE,  # Pillow stamps the current time otherwise
        modDate=FIXED_DATE,
    )
    return buf.getvalue(), angles


def _page_sizes(data: bytes) -> list[tuple[float, float]]:
    pdf = pdfium.PdfDocument(data)
    try:
        return [page.get_size() for page in pdf]
    finally:
        pdf.close()


def _move_evidence(ev: Evidence, angles: list[float], sizes) -> Evidence:
    if ev.bbox is None:
        return ev
    w, h = sizes[ev.page - 1]
    box = _rotate_box(ev.bbox, angles[ev.page - 1], w / 2, h / 2)
    return ev.model_copy(update={"bbox": box})


def scan_gold(gold: GoldDoc, angles: list[float], sizes) -> GoldDoc:
    def move(field):
        return field.model_copy(
            update={"evidence": [_move_evidence(e, angles, sizes) for e in field.evidence]}
        )

    lines = None
    if gold.line_items is not None:
        lines = [{k: move(v) for k, v in line.items()} for line in gold.line_items]
    return gold.model_copy(
        update={
            "fields": {k: move(v) for k, v in gold.fields.items()},
            "line_items": lines,
            "tags": sorted({*gold.tags, SCAN_TAG}),
        }
    )


def scan_docset(src: str | Path, out: str | Path, seed: int, dpi: int = DPI) -> Path:
    """Write a scan-like copy of the document set at ``src`` to ``out``."""
    source = DocSet(src)
    items: list[tuple[ManifestEntry, bytes, GoldDoc]] = []
    for entry in source:
        rng = random.Random(f"scan-{seed}-{entry.doc_id}")
        data = source.path(entry).read_bytes()
        scanned, angles = scan_pdf(data, rng, dpi)
        gold = scan_gold(source.gold(entry), angles, _page_sizes(data))
        tags = sorted({*entry.tags, SCAN_TAG})
        items.append((entry.model_copy(update={"tags": tags}), scanned, gold))
    return write_docset(out, items)
