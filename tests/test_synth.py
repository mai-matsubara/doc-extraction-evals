"""The synthetic set is deterministic, internally consistent, and its gold positions are real."""

from __future__ import annotations

import json
from collections import Counter
from decimal import Decimal

from conftest import ROOT

from doc_extraction_evals.docset import fingerprint
from doc_extraction_evals.doctext import find_quote, overlap_ratio, pdf_pages
from doc_extraction_evals.synth import invoices


def test_same_seed_same_bytes():
    a = invoices.generate(7, 6, "invoices@v1")
    b = invoices.generate(7, 6, "invoices@v1")
    assert [x[1] for x in a] == [x[1] for x in b]
    assert [x[2] for x in a] == [x[2] for x in b]


def test_documents_do_not_change_when_the_set_grows():
    small = invoices.generate(7, 3, "invoices@v1")
    large = invoices.generate(7, 9, "invoices@v1")
    assert [x[1] for x in small] == [x[1] for x in large[:3]]


def test_dev_split_matches_recorded_fingerprint(dev_dir):
    expected = json.loads((ROOT / "packs/invoices/expected/dev.json").read_text())
    assert fingerprint(dev_dir) == expected, (
        "the dev set changed; if intended, run: uv run dex-generate --write-fingerprint"
    )


def test_amounts_add_up_in_gold(dev):
    for e in dev:
        g = dev.gold(e)
        f = {
            k: Decimal(str(v.value)) if v.value is not None else None
            for k, v in g.fields.items()
            if k in ("subtotal", "discount", "shipping", "tax", "total")
        }
        lines = sum(Decimal(str(i["amount"].value)) for i in g.line_items)
        if e.doc_type == "invoice":
            assert lines == f["subtotal"]
            expected = f["subtotal"] - (f["discount"] or 0) + (f["shipping"] or 0) + (f["tax"] or 0)
            assert expected == f["total"], e.doc_id
            for item in g.line_items:
                q, u = Decimal(str(item["quantity"].value)), Decimal(str(item["unit_price"].value))
                assert abs(q * u - Decimal(str(item["amount"].value))) <= Decimal("0.01")
        else:
            if f["subtotal"] is None:
                assert f["tax"] is None and lines == f["total"]
            else:
                assert lines == f["subtotal"] and f["subtotal"] + f["tax"] == f["total"]


def test_every_value_has_evidence_and_nulls_have_none(dev):
    for e in dev:
        g = dev.gold(e)
        for name, f in g.fields.items():
            assert (f.value is None) == (not f.evidence), (e.doc_id, name)


def test_traps_are_present(dev):
    tags = Counter(t for e in dev for t in e.tags)
    for tag in (
        "no_due_date",
        "terms_without_due_date",
        "no_tax",
        "discount",
        "shipping",
        "po_number_distractor",
        "totals_on_page_2",
        "numeric_date_dmy",
        "eu_number_format",
        "symbol_only_currency",
        "receipt_total_only",
    ):
        assert tags[tag] >= 2, tag
    assert Counter(e.doc_type for e in dev) == {"invoice": 40, "receipt": 20}


def test_absent_fields_really_are_absent(dev):
    """A due date that is not printed must not be findable in the text either."""
    for e in dev:
        if "no_due_date" in e.tags or "terms_without_due_date" in e.tags:
            text = " ".join(p.text for p in pdf_pages(dev.path(e))).lower()
            assert "due date" not in text and "payment due" not in text


def test_gold_quotes_are_found_at_their_positions(dev):
    """Gold evidence is exact: each quote is in the page text and its glyphs sit in its box."""
    checked = 0
    for e in list(dev)[:20]:
        pages = pdf_pages(dev.path(e))
        g = dev.gold(e)
        items = [f for f in g.fields.values()] + [f for i in g.line_items for f in i.values()]
        for f in items:
            for ev in f.evidence:
                page = pages[ev.page - 1]
                spans = find_quote(page, ev.quote)
                assert spans, (e.doc_id, ev.quote)
                assert any(overlap_ratio(page.span_box(s, t), ev.bbox) >= 0.5 for s, t in spans)
                checked += 1
    assert checked > 500
