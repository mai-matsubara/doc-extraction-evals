"""CORD receipts to a document set (``packs/cord``).

CORD (Park et al., 2019) is a set of photographed Indonesian shop receipts with
word-level annotations: every word has its text, a four-point box (``quad``) on
the image, and a category such as ``menu.nm`` (item name) or
``total.total_price``. Words of one receipt line share a ``group_id``.

Input: a folder of downloaded files where each receipt is a ``<name>.json``
annotation next to (or in a sibling ``image/`` folder from ``json/``) its
``<name>.png`` or ``<name>.jpg``. Only ``valid_line`` from the annotation is
read, so both the original release and exports of it work as long as they keep
that key. Check this on the first real download (ADR-0010).

Output per receipt:

- ``docs/<id>.pdf``: the photo as a one-page image PDF at 72 dpi (1 px = 1 pt).
- ``gold/<id>.json``: total, subtotal and tax, and line items (name, count,
  price) with their boxes, taken from the annotated words.
- ``ocr/<id>/p1.tsv``: the annotated words in Tesseract's TSV format. This is
  annotator-checked text, cleaner than any OCR engine, and it lets the text
  pipeline run on CORD without Tesseract. Pass ``--ocr-cache`` to the runner to
  use real OCR output instead.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from doc_extraction_evals.docset import Evidence, GoldDoc, GoldField, ManifestEntry, write_docset
from doc_extraction_evals.ocr import OCR_DPI
from doc_extraction_evals.public.common import image_to_pdf, words_to_tsv

HEADER = {
    "total": "total.total_price",
    "subtotal": "sub_total.subtotal_price",
    "tax": "sub_total.tax_price",
}
ITEM = {"description": "menu.nm", "quantity": "menu.cnt", "amount": "menu.price"}

Box = tuple[float, float, float, float]  # left, top, right, bottom in image pixels


def _quad_box(q: dict[str, Any]) -> Box:
    xs = [q[f"x{i}"] for i in range(1, 5)]
    ys = [q[f"y{i}"] for i in range(1, 5)]
    return (min(xs), min(ys), max(xs), max(ys))


def _union(boxes: list[Box]) -> Box:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _evidence(text: str, box: Box, height: float) -> Evidence:
    x0, top, x1, bottom = box
    return Evidence(page=1, quote=text, bbox=(x0, height - bottom, x1, height - top))


def _image_for(json_path: Path) -> Path:
    candidates = [json_path.parent, json_path.parent.parent / "image"]
    for folder in candidates:
        for ext in (".png", ".jpg", ".jpeg"):
            p = folder / f"{json_path.stem}{ext}"
            if p.exists():
                return p
    raise FileNotFoundError(f"no image next to {json_path}")


def _reading_order(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Words row by row (``row_id`` rows ordered top to bottom), left to right in a row."""
    tops: dict[Any, float] = {}
    for w in words:
        key = w.get("row_id")
        tops[key] = min(tops.get(key, float("inf")), _quad_box(w["quad"])[1])
    return sorted(words, key=lambda w: (tops[w.get("row_id")], _quad_box(w["quad"])[0]))


def _lines(valid_line: list[dict[str, Any]]):
    """(category, group_id, text, box) per annotated line.

    Key words (``is_key``: printed labels such as "TOTAL") are left out, so the
    text is the value alone.
    """
    for line in valid_line:
        words = [
            w
            for w in line.get("words", [])
            if str(w.get("text", "")).strip() and not w.get("is_key")
        ]
        if not words:
            continue
        words = _reading_order(words)
        text = " ".join(str(w["text"]).strip() for w in words)
        boxes = [_quad_box(w["quad"]) for w in words]
        yield line.get("category", ""), line.get("group_id"), text, _union(boxes)


def _ocr_lines(valid_line: list[dict[str, Any]]):
    """All words grouped into printed rows (``row_id``), top to bottom, left to right."""
    rows: dict[Any, list[tuple[str, Box]]] = {}
    for li, line in enumerate(valid_line):
        for w in line.get("words", []):
            key = w.get("row_id", f"line-{li}")
            rows.setdefault(key, []).append((str(w.get("text", "")), _quad_box(w["quad"])))
    ordered = sorted(rows.values(), key=lambda ws: min(b[1] for _, b in ws))
    return [sorted(ws, key=lambda w: w[1][0]) for ws in ordered]


def convert(json_path: Path, doc_id: str, pack_tag: str):
    """One receipt: (manifest entry, pdf bytes, gold, ocr tsv)."""
    ann = json.loads(json_path.read_text())
    valid = ann.get("valid_line", [])
    img = Image.open(_image_for(json_path))
    height = img.size[1]
    pdf = image_to_pdf(img)

    lines = list(_lines(valid))
    fields: dict[str, GoldField] = {}
    for name, category in HEADER.items():
        hit = next((ln for ln in lines if ln[0] == category), None)
        fields[name] = (
            GoldField(value=hit[2], evidence=[_evidence(hit[2], hit[3], height)])
            if hit
            else GoldField()
        )

    groups: dict[Any, dict[str, tuple[str, Box]]] = {}
    for category, group, text, box in lines:
        if category.startswith("menu."):
            groups.setdefault(group, {}).setdefault(category, (text, box))
    items = []
    for group in sorted(groups, key=lambda g: (g is None, g)):
        parts = groups[group]
        if ITEM["description"] not in parts:
            continue
        item = {}
        for name, category in ITEM.items():
            if category in parts:
                text, box = parts[category]
                item[name] = GoldField(value=text, evidence=[_evidence(text, box, height)])
            else:
                item[name] = GoldField()
        items.append(item)

    tags = ["source:cord"]
    if fields["tax"].value is None:
        tags.append("no_tax")
    gold = GoldDoc(
        doc_id=doc_id,
        doc_type="receipt",
        pack=pack_tag,
        fields=fields,
        line_items=items,
        tags=tags,
    )
    entry = ManifestEntry(
        doc_id=doc_id,
        doc_type="receipt",
        file=f"docs/{doc_id}.pdf",
        pages=1,
        source=f"public:cord:{json_path.name}",
        tags=tags,
    )
    tsv = words_to_tsv(_ocr_lines(valid), scale=OCR_DPI / 72)
    return entry, pdf, gold, tsv


def import_cord(src: str | Path, out: str | Path, pack_tag: str, limit: int | None = None) -> Path:
    src, out = Path(src), Path(out)
    files = sorted(p for p in src.rglob("*.json") if not p.name.startswith("."))
    if limit:
        files = files[:limit]
    if not files:
        raise SystemExit(f"no annotation .json files under {src}")
    items, ocr = [], {}
    for path in files:
        doc_id = f"cord-{path.stem}"
        entry, pdf, gold, tsv = convert(path, doc_id, pack_tag)
        items.append((entry, pdf, gold))
        ocr[doc_id] = tsv
    write_docset(out, items)
    for doc_id, tsv in ocr.items():
        target = out / "ocr" / doc_id / "p1.tsv"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(tsv)
    return out
