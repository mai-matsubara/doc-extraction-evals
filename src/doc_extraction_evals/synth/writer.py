"""A thin wrapper over a reportlab canvas that remembers where labelled text went.

Every string drawn with a ``key`` is recorded as gold evidence: page, the exact
string, and its bounding box in PDF points. That is what makes evidence
locations in the synthetic set exact rather than annotated (ADR-0002).
"""

from __future__ import annotations

import io
from collections import defaultdict

from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

from doc_extraction_evals.docset import Evidence

REGULAR = "Helvetica"
BOLD = "Helvetica-Bold"


class Writer:
    def __init__(self, pagesize: tuple[float, float]):
        self._buf = io.BytesIO()
        # invariant=1 drops timestamps and random ids, so the same input gives the same bytes.
        self._c = canvas.Canvas(self._buf, pagesize=pagesize, invariant=1)
        self.pagesize = pagesize
        self.page = 1
        self.evidence: dict[str, list[Evidence]] = defaultdict(list)

    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        size: float = 10,
        bold: bool = False,
        align: str = "left",
        key: str | None = None,
    ) -> float:
        """Draw ``s`` and return its width. ``align`` is left, right or center at ``x``."""
        font = BOLD if bold else REGULAR
        self._c.setFont(font, size)
        width = stringWidth(s, font, size)
        if align == "right":
            x0 = x - width
            self._c.drawRightString(x, y, s)
        elif align == "center":
            x0 = x - width / 2
            self._c.drawCentredString(x, y, s)
        else:
            x0 = x
            self._c.drawString(x, y, s)
        if key is not None:
            bbox = (
                round(x0, 2),
                round(y - 0.25 * size, 2),
                round(x0 + width, 2),
                round(y + 0.9 * size, 2),
            )
            self.evidence[key].append(Evidence(page=self.page, quote=s, bbox=bbox))
        return width

    def rule(self, x0: float, y: float, x1: float, width: float = 0.5) -> None:
        self._c.setLineWidth(width)
        self._c.line(x0, y, x1, y)

    def new_page(self) -> None:
        self._c.showPage()
        self.page += 1

    def finish(self) -> tuple[bytes, int]:
        self._c.showPage()
        self._c.save()
        return self._buf.getvalue(), self.page
