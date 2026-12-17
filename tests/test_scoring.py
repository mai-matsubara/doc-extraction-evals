from __future__ import annotations

from doc_extraction_evals.checks import field_check_status, run_checks
from doc_extraction_evals.docset import Evidence, PredField, Prediction
from doc_extraction_evals.doctext import PageText, find_quote
from doc_extraction_evals.extractors import gold_to_prediction
from doc_extraction_evals.scoring import align_lines, score_document


def _first_invoice(dev, tag=None):
    for e in dev:
        if e.doc_type == "invoice" and (tag is None or tag in e.tags):
            return e, dev.gold(e)
    raise AssertionError("no such document")


def _rows(pack, gold, pred, pages=None):
    return {r.field: r for r in score_document(pack, gold, pred, pages).rows}


def test_outcomes(pack, dev):
    _, gold = _first_invoice(dev, "no_due_date")
    pred = gold_to_prediction(gold)
    pred.fields["total"] = PredField(value=None)  # omission
    pred.fields["due_date"] = PredField(value="2026-12-31")  # hallucination
    pred.fields["subtotal"] = PredField(value=gold.fields["total"].value)  # wrong field
    pred.fields["invoice_date"] = PredField(value="not a date")
    rows = _rows(pack, gold, pred)
    assert rows["total"].outcome == "omission"
    assert rows["due_date"].outcome == "hallucination"
    assert rows["subtotal"].outcome == "incorrect"
    assert rows["subtotal"].error == "field_confusion"
    assert rows["invoice_date"].error == "format_error"
    assert rows["vendor_name"].outcome == "correct"


def test_day_month_swap_is_named(pack, dev):
    for e in dev:
        g = dev.gold(e)
        d = g.fields.get("invoice_date")
        if d is not None and int(d.value[8:]) <= 12 and d.value[5:7] != d.value[8:]:
            y, m, day = d.value.split("-")
            pred = gold_to_prediction(g)
            pred.fields["invoice_date"] = PredField(value=f"{y}-{day}-{m}")
            assert _rows(pack, g, pred)["invoice_date"].error == "day_month_swap"
            return
    raise AssertionError("no suitable document")


def test_correct_absent_counts_as_correct(pack, dev):
    _, gold = _first_invoice(dev, "no_tax")
    rows = _rows(pack, gold, gold_to_prediction(gold))
    assert rows["tax"].outcome == "correct_absent" and rows["tax"].is_correct


def test_line_alignment_tolerates_reordering_and_missing_lines(pack, dev):
    _, gold = _first_invoice(dev)
    pred = gold_to_prediction(gold)
    items = list(reversed(pred.line_items))
    extra = {k: PredField(value=v.value) for k, v in items[0].items()}
    extra["description"] = PredField(value="Completely different service")
    pred.line_items = items[1:] + [extra]
    rows = _rows(pack, gold, pred)
    line_rows = [r for r in rows.values() if r.field.startswith("line_items")]
    outcomes = {r.outcome for r in line_rows}
    assert "omission" in outcomes and "hallucination" in outcomes
    correct = [r for r in line_rows if r.outcome == "correct"]
    assert len(correct) == (len(gold.line_items) - 1) * 4


def test_align_lines_prefers_exact_then_similar():
    def item(d):
        return {"description": PredField(value=d)}

    gold = [item("Steel bracket 40mm"), item("Label roll")]
    pred = [item("label roll"), item("Steel bracket, 40 mm"), item("Freight")]
    pairs = align_lines(gold, pred, "description")
    assert (1, 0) in pairs and (0, 1) in pairs and (None, 2) in pairs


def test_evidence_checks(pack, dev):
    from doc_extraction_evals.doctext import pdf_pages

    e, gold = _first_invoice(dev)
    pages = pdf_pages(dev.path(e))
    pred = gold_to_prediction(gold)
    total = pred.fields["total"]
    pred.fields["subtotal"] = PredField(
        value=gold.fields["subtotal"].value,
        evidence=Evidence(page=1, quote="this text is not there"),
    )
    pred.fields["invoice_number"] = PredField(
        value=gold.fields["invoice_number"].value,
        evidence=Evidence(page=total.evidence.page, quote=total.evidence.quote),
    )
    rows = _rows(pack, gold, pred, pages)
    assert rows["total"].quote_found and rows["total"].value_in_quote
    assert rows["total"].location_match
    assert rows["subtotal"].quote_found is False and rows["subtotal"].value_in_quote is False
    # Right value, quote from elsewhere: found, but neither contains the value nor sits at it.
    assert rows["invoice_number"].quote_found
    assert rows["invoice_number"].value_in_quote is False
    assert rows["invoice_number"].location_match is False


def test_find_quote_ignores_line_breaks_and_case():
    page = PageText("Amount due\r\n29.573,74 €", [None] * 23)
    assert find_quote(page, "amount due 29.573,74 €") == [(0, 23)]
    assert find_quote(page, "") == []


def test_checks_catch_a_wrong_total_without_gold(pack, dev):
    _, gold = _first_invoice(dev)
    pred = gold_to_prediction(gold)
    pred.fields["total"] = PredField(value=float(gold.fields["total"].value) + 10)
    spec = pack.doc_type("invoice")
    results = run_checks(spec, pred, pack.tolerances)
    status = field_check_status(results)
    assert status["total"] is False
    assert all(r.passed for r in results if "line_items:" in r.name)


def test_checks_skip_when_values_are_missing(pack):
    spec = pack.doc_type("receipt")
    results = run_checks(spec, Prediction(fields={"total": PredField(value=10)}), pack.tolerances)
    assert all(r.passed is None for r in results)


def test_routing_rejects_ungrounded_and_inconsistent_fields(pack, dev):
    from doc_extraction_evals.doctext import pdf_pages

    e, gold = _first_invoice(dev)
    pages = pdf_pages(dev.path(e))
    pred = gold_to_prediction(gold)
    pred.fields["vendor_name"].evidence = Evidence(page=1, quote="nowhere")
    pred.fields["total"] = PredField(
        value=float(gold.fields["total"].value) + 10, evidence=pred.fields["total"].evidence
    )
    rows = _rows(pack, gold, pred, pages)
    assert rows["customer_name"].accepted(pack.routing)
    assert not rows["vendor_name"].accepted(pack.routing)
    assert not rows["total"].accepted(pack.routing)  # value not in its quote, checks fail


def test_loose_quote_match_ignores_ocr_punctuation_but_never_digits():
    from doc_extraction_evals.doctext import find_quote_loose

    page = PageText("1 x—Croissant: 3.10\nSubtotal:” $4,558.33\nTAX 1 172 BOX", [None] * 52)
    assert find_quote(page, "1 x Croissant 3.10") == []
    assert find_quote_loose(page, "1 x Croissant 3.10")  # dash and colon from OCR
    assert find_quote_loose(page, "1 x Croissent 3.10")  # 1 edit in 14 characters is allowed
    assert find_quote_loose(page, "1 x Craissent 3.10") == []  # 2 edits are not
    assert find_quote_loose(page, "Subtotal $4,558.23") == []  # a digit differs
    assert find_quote_loose(page, "TAX 11,72") == []  # same digits, other numbers
    assert find_quote_loose(page, "x") == []  # too short to compare loosely
