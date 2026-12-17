"""Synthetic invoices and receipts with exact gold labels (ADR-0002).

Each document is built from its own ``random.Random`` seeded with
``"{seed}-{index}"``, so a document does not change when the set grows.
Values are chosen first, then rendered; the renderer records where each value
was printed. Traps are recorded as tags on the document:

- ``no_due_date`` / ``terms_without_due_date``: no due date printed (the second
  prints "Net 30", which is not a date; the gold value is null).
- ``no_tax``, ``discount``, ``shipping``: optional amounts absent or present.
- ``po_number_distractor``, ``customer_id_distractor``: other identifiers near
  the invoice number.
- ``totals_on_page_2``: enough lines that the table and totals spill to page 2.
- ``numeric_date_dmy`` / ``numeric_date_mdy``: dates like 04/03/2026; day-first
  for EUR/GBP documents, month-first for USD ones.
- ``eu_number_format``: 1.234,50 € style amounts.
- ``symbol_only_currency``: no ISO code printed, only the symbol.
- ``customer_upper``: the customer printed in capitals.
- ``receipt_total_only``: a receipt that prints neither subtotal nor tax.
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

from doc_extraction_evals.docset import Evidence, GoldDoc, GoldField, ManifestEntry
from doc_extraction_evals.synth import names
from doc_extraction_evals.synth.writer import Writer

CENT = Decimal("0.01")
LETTER = (612.0, 792.0)
A4 = (595.0, 842.0)
SYMBOL = {"USD": "$", "EUR": "€", "GBP": "£"}
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def q(x: float | Decimal) -> Decimal:
    return Decimal(str(x)).quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass
class Style:
    currency: str
    eu_numbers: bool
    date_style: str  # iso | long | short | numeric
    symbol_only: bool

    def money(self, d: Decimal, *, sign: str = "") -> str:
        sym = SYMBOL[self.currency]
        if self.eu_numbers:
            whole, frac = f"{d:,.2f}".split(".")
            return f"{sign}{whole.replace(',', '.')},{frac} {sym}"
        return f"{sign}{sym}{d:,.2f}"

    def number(self, d: Decimal) -> str:
        """An amount without the currency symbol (table cells)."""
        if self.eu_numbers:
            whole, frac = f"{d:,.2f}".split(".")
            return f"{whole.replace(',', '.')},{frac}"
        return f"{d:,.2f}"

    def date(self, d: dt.date) -> str:
        if self.date_style == "iso":
            return d.isoformat()
        if self.date_style == "long":
            return f"{MONTHS[d.month - 1]} {d.day}, {d.year}"
        if self.date_style == "short":
            return f"{d.day} {MONTHS[d.month - 1][:3]} {d.year}"
        if self.currency == "USD":
            return f"{d.month:02d}/{d.day:02d}/{d.year}"
        return f"{d.day:02d}/{d.month:02d}/{d.year}"


@dataclass
class Line:
    description: str
    quantity: int
    unit_price: Decimal

    @property
    def amount(self) -> Decimal:
        return q(self.unit_price * self.quantity)


@dataclass
class Doc:
    doc_id: str
    doc_type: str
    template: str
    style: Style
    values: dict[str, object]
    lines: list[Line]
    tags: list[str] = field(default_factory=list)
    extras: dict[str, str] = field(default_factory=dict)


# --------------------------------------------------------------------------- values


def _style(rng: random.Random, currency: str, tags: list[str]) -> Style:
    eu = currency == "EUR" and rng.random() < 0.7
    date_style = rng.choice(["iso", "long", "short", "numeric", "numeric"])
    symbol_only = rng.random() < 0.35
    if eu:
        tags.append("eu_number_format")
    if date_style == "numeric":
        tags.append("numeric_date_mdy" if currency == "USD" else "numeric_date_dmy")
    if symbol_only:
        tags.append("symbol_only_currency")
    return Style(currency, eu, date_style, symbol_only)


def _date(rng: random.Random) -> dt.date:
    return dt.date(2026, 1, 1) + dt.timedelta(days=rng.randint(0, 333))


def build_invoice(rng: random.Random, doc_id: str, template: str) -> Doc:
    tags = [f"template:{template}"]
    currency = "USD" if template == "classic" else rng.choice(["EUR", "GBP", "USD"])
    style = _style(rng, currency, tags)
    n_lines = rng.randint(26, 34) if rng.random() < 0.15 else rng.randint(1, 8)
    goods = rng.sample(names.GOODS, k=min(n_lines, len(names.GOODS)))
    while len(goods) < n_lines:  # long invoices repeat goods with a batch suffix
        base = rng.choice(names.GOODS)
        goods.append((f"{base[0]} (batch {len(goods) + 1})", base[1], base[2]))
    lines = [
        Line(d, rng.choice([1, 1, 2, 3, 5, 10, 12, 25]), q(rng.uniform(lo, hi)))
        for d, lo, hi in goods
    ]
    subtotal = sum((ln.amount for ln in lines), Decimal(0))
    discount = shipping = tax = None
    if rng.random() < 0.3:
        discount = q(subtotal * Decimal(rng.choice(["0.05", "0.1", "0.15"])))
        tags.append("discount")
    if rng.random() < 0.3:
        shipping = q(rng.uniform(8, 60))
        tags.append("shipping")
    if rng.random() < 0.2:
        tags.append("no_tax")
        rate = None
    else:
        rate = Decimal(
            rng.choice(
                ["0.0725", "0.08", "0.1", "0.2"]
                if currency != "USD"
                else ["0.0625", "0.0725", "0.0825", "0.1025"]
            )
        )
        base = subtotal - (discount or 0) + (shipping or 0)
        tax = q(base * rate)
    total = subtotal - (discount or 0) + (shipping or 0) + (tax or 0)
    issued = _date(rng)
    due = issued + dt.timedelta(days=rng.choice([15, 30, 45]))
    extras: dict[str, str] = {}
    r = rng.random()
    if r < 0.15:
        due = None
        tags.append("no_due_date")
    elif r < 0.3:
        due = None
        tags.append("terms_without_due_date")
        extras["terms"] = rng.choice(["Net 30", "Net 15", "Due on receipt"])
    if rng.random() < 0.5:
        extras["po_number"] = f"PO-{rng.randint(10000, 99999)}"
        tags.append("po_number_distractor")
    if rng.random() < 0.3:
        extras["customer_id"] = f"CUST-{rng.randint(100, 9999):04d}"
        tags.append("customer_id_distractor")
    if rng.random() < 0.25:
        tags.append("customer_upper")
    if rate is not None:
        extras["tax_rate"] = f"{format((rate * 100).normalize(), 'f')}%"
    number = rng.choice(
        [
            f"INV-2026-{rng.randint(1, 9999):04d}",
            f"A-{rng.randint(10000, 99999)}",
            f"2026/{rng.randint(100, 999)}",
        ]
    )
    values = {
        "vendor_name": names.company(rng),
        "customer_name": names.company(rng),
        "invoice_number": number,
        "invoice_date": issued,
        "due_date": due,
        "currency": currency,
        "subtotal": subtotal,
        "discount": discount,
        "shipping": shipping,
        "tax": tax,
        "total": total,
    }
    return Doc(doc_id, "invoice", template, style, values, lines, tags, extras)


def build_receipt(rng: random.Random, doc_id: str) -> Doc:
    tags = ["template:thermal"]
    currency = rng.choice(["USD", "USD", "EUR", "GBP"])
    style = _style(rng, currency, tags)
    style.symbol_only = True  # receipts rarely print a currency code
    if "symbol_only_currency" not in tags:
        tags.append("symbol_only_currency")
    items = rng.sample(names.FOOD, k=rng.randint(1, 7))
    lines = [Line(d, rng.choice([1, 1, 1, 2, 3]), q(rng.uniform(lo, hi))) for d, lo, hi in items]
    subtotal = sum((ln.amount for ln in lines), Decimal(0))
    if rng.random() < 0.2:
        tags.append("receipt_total_only")
        sub_v, tax_v, total = None, None, subtotal
    else:
        tax_v = q(subtotal * Decimal(rng.choice(["0.0725", "0.0875", "0.1", "0.2"])))
        sub_v, total = subtotal, subtotal + tax_v
    payment = rng.choice(["cash", "card", "card", "mobile", None])
    if payment is None:
        tags.append("no_payment_method")
    values = {
        "merchant_name": names.shop(rng),
        "transaction_date": _date(rng),
        "currency": currency,
        "subtotal": sub_v,
        "tax": tax_v,
        "total": total,
        "payment_method": payment,
    }
    extras = {"time": f"{rng.randint(7, 21):02d}:{rng.randint(0, 59):02d}"}
    return Doc(doc_id, "receipt", "thermal", style, values, lines, tags, extras)


# --------------------------------------------------------------------------- rendering


def _render_invoice_classic(doc: Doc) -> Writer:
    v, s, x = doc.values, doc.style, doc.extras
    w = Writer(LETTER)
    w.text(50, 740, str(v["vendor_name"]), size=16, bold=True, key="vendor_name")
    for i, ln in enumerate(names.address(random.Random(doc.doc_id + "v"))):
        w.text(50, 722 - 13 * i, ln, size=9)
    w.text(562, 740, "INVOICE", size=20, bold=True, align="right")
    rows: list[tuple[str, str, str | None]] = [
        ("Invoice No.", str(v["invoice_number"]), "invoice_number"),
        ("Invoice Date", s.date(v["invoice_date"]), "invoice_date"),
    ]
    if v["due_date"] is not None:
        rows.append(("Due Date", s.date(v["due_date"]), "due_date"))
    if "terms" in x:
        rows.append(("Terms", x["terms"], None))
    if "po_number" in x:
        rows.append(("PO Number", x["po_number"], None))
    if "customer_id" in x:
        rows.append(("Customer ID", x["customer_id"], None))
    for i, (label, value, key) in enumerate(rows):
        y = 712 - 14 * i
        w.text(400, y, label, size=9, bold=True)
        w.text(562, y, value, size=9, align="right", key=key)
    w.text(50, 650, "Bill To", size=10, bold=True)
    cust = str(v["customer_name"])
    shown = cust.upper() if "customer_upper" in doc.tags else cust
    w.text(50, 636, shown, size=10, key="customer_name")
    for i, ln in enumerate(names.address(random.Random(doc.doc_id + "c"))):
        w.text(50, 622 - 12 * i, ln, size=9)
    if not s.symbol_only:
        w.text(50, 585, "Currency:", size=9, bold=True)
        w.text(100, 585, s.currency, size=9, key="currency")
    y = _table(
        w,
        doc,
        top=560,
        cols=(50, 380, 470, 562),
        headers=("Description", "Qty", "Unit Price", "Amount"),
        continued=f"Invoice {v['invoice_number']}",
    )
    _totals(
        w,
        doc,
        y,
        label_x=470,
        value_x=562,
        labels={
            "subtotal": "Subtotal",
            "discount": "Discount",
            "shipping": "Shipping",
            "tax": f"Tax ({x.get('tax_rate', '')})",
            "total": "Total",
        },
        continued=f"Invoice {v['invoice_number']}",
    )
    w.text(50, 60, "Thank you for your business.", size=8)
    return w


def _render_invoice_modern(doc: Doc) -> Writer:
    v, s, x = doc.values, doc.style, doc.extras
    w = Writer(A4)
    w.text(45, 790, "Invoice", size=24, bold=True)
    w.text(550, 795, str(v["vendor_name"]), size=12, bold=True, align="right", key="vendor_name")
    for i, ln in enumerate(names.address(random.Random(doc.doc_id + "v"))):
        w.text(550, 780 - 11 * i, ln, size=8, align="right")
    cells: list[tuple[str, str, str | None]] = [
        ("Invoice #", str(v["invoice_number"]), "invoice_number"),
        ("Issued", s.date(v["invoice_date"]), "invoice_date"),
    ]
    if v["due_date"] is not None:
        cells.append(("Payment due", s.date(v["due_date"]), "due_date"))
    elif "terms" in x:
        cells.append(("Payment terms", x["terms"], None))
    if "po_number" in x:
        cells.append(("Your order ref.", x["po_number"], None))
    if "customer_id" in x:
        cells.append(("Account", x["customer_id"], None))
    for i, (label, value, key) in enumerate(cells):
        cx = 45 + 105 * i
        w.text(cx, 735, label, size=8)
        w.text(cx, 721, value, size=10, bold=True, key=key)
    w.text(45, 685, "Billed to", size=8)
    cust = str(v["customer_name"])
    shown = cust.upper() if "customer_upper" in doc.tags else cust
    w.text(45, 671, shown, size=11, bold=True, key="customer_name")
    if not s.symbol_only:
        w.text(550, 685, "Currency", size=8, align="right")
        w.text(550, 671, s.currency, size=11, bold=True, align="right", key="currency")
    y = _table(
        w,
        doc,
        top=630,
        cols=(45, 360, 450, 550),
        headers=("Item", "Qty", "Price", "Total"),
        continued=f"Invoice {v['invoice_number']} - continued",
    )
    tax_label = (
        f"VAT {x['tax_rate']}"
        if s.currency != "USD" and "tax_rate" in x
        else (f"Sales tax {x.get('tax_rate', '')}")
    )
    _totals(
        w,
        doc,
        y,
        label_x=450,
        value_x=550,
        labels={
            "subtotal": "Net amount",
            "discount": "Discount",
            "shipping": "Delivery",
            "tax": tax_label,
            "total": "Amount due",
        },
        continued=f"Invoice {v['invoice_number']} - continued",
    )
    return w


def _table(
    w: Writer,
    doc: Doc,
    *,
    top: float,
    cols: tuple[float, float, float, float],
    headers: tuple[str, str, str, str],
    continued: str,
) -> float:
    s = doc.style

    def header(y: float) -> None:
        w.text(cols[0], y, headers[0], size=9, bold=True)
        for c, h in zip(cols[1:], headers[1:], strict=True):
            w.text(c, y, h, size=9, bold=True, align="right")
        w.rule(cols[0], y - 5, cols[3])

    header(top)
    y = top - 20
    for i, ln in enumerate(doc.lines):
        if y < 110:
            w.text(cols[0], 80, "Continued on next page", size=8)
            w.new_page()
            w.text(cols[0], w.pagesize[1] - 60, continued, size=10, bold=True)
            y = w.pagesize[1] - 100
            header(y)
            y -= 20
        k = f"line_items.{i}"
        w.text(cols[0], y, ln.description, size=9, key=f"{k}.description")
        w.text(cols[1], y, str(ln.quantity), size=9, align="right", key=f"{k}.quantity")
        if "unit_price" in _line_fields(doc):
            w.text(
                cols[2], y, s.number(ln.unit_price), size=9, align="right", key=f"{k}.unit_price"
            )
        w.text(cols[3], y, s.number(ln.amount), size=9, align="right", key=f"{k}.amount")
        y -= 18
    return y


def _totals(
    w: Writer,
    doc: Doc,
    y: float,
    *,
    label_x: float,
    value_x: float,
    labels: dict[str, str],
    continued: str,
) -> None:
    v, s = doc.values, doc.style
    rows = [k for k in ("subtotal", "discount", "shipping", "tax", "total") if v[k] is not None]
    if y - 18 * len(rows) < 70:
        w.text(label_x - 120, 80, "Totals on next page", size=8)
        w.new_page()
        w.text(label_x - 120, w.pagesize[1] - 60, continued, size=10, bold=True)
        y = w.pagesize[1] - 100
    y -= 10
    w.rule(label_x - 120, y + 8, value_x)
    for k in rows:
        bold = k == "total"
        sign = "-" if k == "discount" else ""
        w.text(label_x, y, labels[k], size=10 if bold else 9, bold=bold, align="right")
        w.text(
            value_x,
            y,
            s.money(v[k], sign=sign),
            size=10 if bold else 9,
            bold=bold,
            align="right",
            key=k,
        )
        if k == "total" and s.symbol_only:
            w.evidence["currency"].append(w.evidence["total"][-1])
        y -= 18


def _line_fields(doc: Doc) -> tuple[str, ...]:
    return (
        ("description", "quantity", "unit_price", "amount")
        if doc.doc_type == "invoice"
        else ("description", "quantity", "amount")
    )


def _render_receipt(doc: Doc) -> Writer:
    v, s, x = doc.values, doc.style, doc.extras
    height = 330 + 16 * len(doc.lines)
    w = Writer((226.0, float(height)))
    mid, right = 113.0, 214.0
    y = height - 30
    w.text(
        mid,
        y,
        str(v["merchant_name"]).upper(),
        size=12,
        bold=True,
        align="center",
        key="merchant_name",
    )
    for ln in names.address(random.Random(doc.doc_id + "m")):
        y -= 13
        w.text(mid, y, ln, size=8, align="center")
    y -= 24
    w.text(12, y, "Date", size=8)
    w.text(45, y, s.date(v["transaction_date"]), size=8, key="transaction_date")
    w.text(right, y, x["time"], size=8, align="right")
    y -= 10
    w.rule(12, y, right)
    for i, ln in enumerate(doc.lines):
        y -= 16
        k = f"line_items.{i}"
        w.text(12, y, f"{ln.quantity} x", size=8, key=f"{k}.quantity")
        w.text(36, y, ln.description, size=8, key=f"{k}.description")
        w.text(right, y, s.number(ln.amount), size=8, align="right", key=f"{k}.amount")
    y -= 10
    w.rule(12, y, right)
    if v["subtotal"] is not None:
        y -= 15
        w.text(12, y, "SUBTOTAL", size=8)
        w.text(right, y, s.number(v["subtotal"]), size=8, align="right", key="subtotal")
    if v["tax"] is not None:
        y -= 13
        w.text(12, y, "TAX", size=8)
        w.text(right, y, s.number(v["tax"]), size=8, align="right", key="tax")
    y -= 18
    w.text(12, y, "TOTAL", size=11, bold=True)
    w.text(right, y, s.money(v["total"]), size=11, bold=True, align="right", key="total")
    w.evidence["currency"].append(w.evidence["total"][-1])
    if v["payment_method"] is not None:
        y -= 18
        label = {"cash": "CASH", "card": "CARD", "mobile": "MOBILE PAY"}[str(v["payment_method"])]
        w.text(12, y, "PAID BY", size=8)
        w.text(60, y, label, size=8, key="payment_method")
    if "receipt_total_only" in doc.tags:
        y -= 14
        w.text(mid, y, "Prices include tax", size=7, align="center")
    y -= 24
    w.text(mid, y, "Thank you!", size=8, align="center")
    return w


# --------------------------------------------------------------------------- gold


def _json_value(value: object) -> object:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dt.date):
        return value.isoformat()
    return value


def _gold(doc: Doc, w: Writer, pack_tag: str) -> GoldDoc:
    ev = w.evidence
    fields = {}
    for name, value in doc.values.items():
        evidence: list[Evidence] = ev.get(name, []) if value is not None else []
        if value is not None and not evidence:
            raise AssertionError(f"{doc.doc_id}: {name} has a value but was not printed")
        fields[name] = GoldField(value=_json_value(value), evidence=evidence)
    items = []
    for i, ln in enumerate(doc.lines):
        item = {}
        for sub in _line_fields(doc):
            item[sub] = GoldField(
                value=_json_value(getattr(ln, sub)), evidence=ev[f"line_items.{i}.{sub}"]
            )
        items.append(item)
    return GoldDoc(
        doc_id=doc.doc_id,
        doc_type=doc.doc_type,
        pack=pack_tag,
        fields=fields,
        line_items=items,
        tags=doc.tags,
    )


def render(doc: Doc, pack_tag: str) -> tuple[bytes, int, GoldDoc]:
    if doc.doc_type == "receipt":
        w = _render_receipt(doc)
    elif doc.template == "modern":
        w = _render_invoice_modern(doc)
    else:
        w = _render_invoice_classic(doc)
    if w.evidence["total"][-1].page > 1:
        doc.tags.append("totals_on_page_2")
    gold = _gold(doc, w, pack_tag)
    data, pages = w.finish()
    return data, pages, gold


def generate(
    seed: int, count: int, pack_tag: str, prefix: str = "inv"
) -> list[tuple[ManifestEntry, bytes, GoldDoc]]:
    """``count`` documents: two thirds invoices (classic and modern), one third receipts."""
    out = []
    for i in range(count):
        rng = random.Random(f"{seed}-{i}")
        doc_id = f"{prefix}-s{seed}-{i:04d}"
        kind = ("classic", "modern", "receipt")[i % 3]
        doc = build_receipt(rng, doc_id) if kind == "receipt" else build_invoice(rng, doc_id, kind)
        data, pages, gold = render(doc, pack_tag)
        entry = ManifestEntry(
            doc_id=doc_id,
            doc_type=doc.doc_type,
            file=f"docs/{doc_id}.pdf",
            pages=pages,
            source=f"synthetic:invoices:seed={seed}",
            tags=doc.tags,
        )
        out.append((entry, data, gold))
    return out
