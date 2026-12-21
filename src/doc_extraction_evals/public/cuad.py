"""CUAD contracts to a document set (``packs/cuad``).

CUAD (Hendrycks et al., 2021) is a set of commercial contracts in which
lawyers marked the passages that answer 41 questions ("categories"), such as
the governing law or the renewal term. It ships as one SQuAD-style JSON file::

    {"data": [{"title": ..., "paragraphs": [{"context": <contract text>,
        "qas": [{"id": "<title>__<Category>", "question": ..., "is_impossible": bool,
                 "answers": [{"text": ..., "answer_start": <char offset>}]}]}]}]}

The pack uses a few categories (``CATEGORIES``). Each contract's text is laid
out on Letter pages with reportlab, keeping the position of every character,
so the gold evidence has a page and a box like the synthetic invoices do. A
gold value is the list of marked passages; a prediction is right when it
overlaps one of them enough (``clause`` type, ADR-0003).

Only the text is used: the original contract PDFs differ in layout, which this
pack does not try to reproduce. Check the format on the first real download
(ADR-0010).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

from doc_extraction_evals.docset import Evidence, GoldDoc, GoldField, ManifestEntry, write_docset

# pack field -> CUAD category (the part of the question id after "__")
CATEGORIES = {
    "agreement_date": "Agreement Date",
    "governing_law": "Governing Law",
    "expiration_date": "Expiration Date",
    "renewal_term": "Renewal Term",
    "termination_for_convenience": "Termination For Convenience",
    "cap_on_liability": "Cap On Liability",
}

FONT, SIZE, LEADING = "Helvetica", 10, 13
LEFT, TOP, BOTTOM = 72, 792 - 72, 72
WIDTH = 612 - 2 * 72


def sanitize(text: str) -> str:
    """Same-length text that the standard PDF font can draw and extract.

    Characters outside Windows-1252 become "?", tabs and other spaces become a
    plain space. Keeping the length keeps CUAD's character offsets valid.
    """
    out = []
    for ch in text:
        if ch == "\n":
            out.append(ch)
        elif ch.isspace():
            out.append(" ")
        else:
            try:
                ch.encode("cp1252")
                out.append(ch)
            except UnicodeEncodeError:
                out.append("?")
    return "".join(out)


@dataclass
class Line:
    page: int  # 1-based
    y: float  # baseline
    start: int  # offsets into the contract text
    end: int


def layout(text: str) -> list[Line]:
    """Greedy word wrap of ``text`` onto Letter pages, keeping character offsets."""
    lines: list[Line] = []
    page, y = 1, TOP

    def emit(start: int, end: int) -> None:
        nonlocal page, y
        if y < BOTTOM:
            page, y = page + 1, TOP
        lines.append(Line(page, y, start, end))
        y -= LEADING

    pos = 0
    for para in text.split("\n"):
        words = [(m.start() + pos, m.end() + pos) for m in re.finditer(r"\S+", para)]
        if not words:
            y -= LEADING / 2  # blank line: a little space, no line
        else:
            start, end = words[0]
            for ws, we in words[1:]:
                if stringWidth(text[start:we], FONT, SIZE) <= WIDTH:
                    end = we
                else:
                    emit(start, end)
                    start, end = ws, we
            emit(start, end)
        pos += len(para) + 1
    return lines


def render(text: str, lines: list[Line]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter, invariant=1)
    c.setFont(FONT, SIZE)
    page = 1
    for line in lines:
        while line.page > page:
            c.showPage()
            c.setFont(FONT, SIZE)
            page += 1
        c.drawString(LEFT, line.y, text[line.start : line.end])
    c.showPage()
    c.save()
    return buf.getvalue()


def evidence_for(text: str, lines: list[Line], start: int, end: int) -> list[Evidence]:
    """One evidence entry per page the span [start, end) is printed on."""
    by_page: dict[int, list[tuple[float, float, float, float, int, int]]] = {}
    for line in lines:
        s, e = max(start, line.start), min(end, line.end)
        if s >= e:
            continue
        x0 = LEFT + stringWidth(text[line.start : s], FONT, SIZE)
        x1 = LEFT + stringWidth(text[line.start : e], FONT, SIZE)
        box = (x0, line.y - 0.25 * SIZE, x1, line.y + 0.9 * SIZE, s, e)
        by_page.setdefault(line.page, []).append(box)
    out = []
    for page, boxes in sorted(by_page.items()):
        s, e = boxes[0][4], boxes[-1][5]
        out.append(
            Evidence(
                page=page,
                quote=" ".join(text[s:e].split()),
                bbox=(
                    round(min(b[0] for b in boxes), 2),
                    round(min(b[1] for b in boxes), 2),
                    round(max(b[2] for b in boxes), 2),
                    round(max(b[3] for b in boxes), 2),
                ),
            )
        )
    return out


def _doc_id(title: str) -> str:
    """A readable id that stays unique: the slug is cut to 60 characters, and many
    CUAD titles only differ after that, so a short hash of the full title follows."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    digest = hashlib.sha256(title.encode()).hexdigest()[:8]
    return f"cuad-{slug[:60].rstrip('-')}-{digest}"


def convert(contract: dict, pack_tag: str):
    """One contract: (manifest entry, pdf bytes, gold) and its page count."""
    para = contract["paragraphs"][0]
    text = sanitize(para["context"])
    lines = layout(text)
    pdf = render(text, lines)
    pages = lines[-1].page if lines else 1
    by_category = {qa["id"].rsplit("__", 1)[-1]: qa for qa in para["qas"]}
    fields: dict[str, GoldField] = {}
    tags = ["source:cuad"]
    for name, category in CATEGORIES.items():
        qa = by_category.get(category)
        answers = [] if qa is None or qa.get("is_impossible") else qa.get("answers", [])
        values, evidence = [], []
        for a in answers:
            start = a["answer_start"]
            end = start + len(a["text"])
            value = " ".join(text[start:end].split())
            if value and value not in values:
                values.append(value)
                evidence += evidence_for(text, lines, start, end)
        fields[name] = GoldField(value=values or None, evidence=evidence)
        if not values:
            tags.append(f"absent:{name}")
    doc_id = _doc_id(contract["title"])
    gold = GoldDoc(
        doc_id=doc_id, doc_type="contract", pack=pack_tag, fields=fields, line_items=None, tags=tags
    )
    entry = ManifestEntry(
        doc_id=doc_id,
        doc_type="contract",
        file=f"docs/{doc_id}.pdf",
        pages=pages,
        source="public:cuad",
        tags=tags,
    )
    return entry, pdf, gold


def import_cuad(
    src: str | Path,
    out: str | Path,
    pack_tag: str,
    limit: int | None = None,
    max_pages: int | None = None,
) -> Path:
    """Convert contracts from CUAD's JSON file, skipping ones longer than ``max_pages``."""
    data = json.loads(Path(src).read_text())["data"]
    items = []
    for contract in data:
        entry, pdf, gold = convert(contract, pack_tag)
        if max_pages and entry.pages > max_pages:
            continue
        items.append((entry, pdf, gold))
        if limit and len(items) >= limit:
            break
    if not items:
        raise SystemExit("no contracts converted; check the file or raise --max-pages")
    return write_docset(out, items)
