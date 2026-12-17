from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from doc_extraction_evals import normalize as n
from doc_extraction_evals.compare import Unparseable, same_value, value_in_text
from doc_extraction_evals.pack import FieldSpec, Tolerances

TOL = Tolerances()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$1,234.50", "1234.50"),
        ("1.234,50 €", "1234.50"),
        ("-4.740,86 €", "-4740.86"),
        ("(12.00)", "-12.00"),
        ("20,37", "20.37"),
        ("1,234", "1234"),
        ("1.234", "1234"),
        ("12.5", "12.5"),
        ("USD 99", "99"),
        (42, "42"),
    ],
)
def test_parse_decimal(text, expected):
    assert n.parse_decimal(text) == Decimal(expected)


def test_parse_decimal_rejects_text():
    assert n.parse_decimal("N/A") is None
    assert n.parse_decimal(True) is None


def test_amounts_in_keeps_table_cells_apart():
    assert n.amounts_in("Pallet wrap 25 24,23 605,75") == [
        Decimal(25),
        Decimal("24.23"),
        Decimal("605.75"),
    ]


@pytest.mark.parametrize("text", ["2026-03-04", "March 4, 2026", "4 Mar 2026", "Mar. 4 2026"])
def test_parse_date_unambiguous(text):
    assert n.parse_date(text) == dt.date(2026, 3, 4)


def test_numeric_dates_are_ambiguous():
    assert n.parse_date("04/03/2026") is None
    assert n.date_candidates("Issued 04/03/2026") == {dt.date(2026, 3, 4), dt.date(2026, 4, 3)}
    assert n.date_candidates("25/03/2026") == {dt.date(2026, 3, 25)}


def test_names_ignore_case_punctuation_and_legal_suffix():
    assert n.norm_name("KESTREL OPTICS, LLC") == n.norm_name("Kestrel Optics")
    assert n.norm_name("Co.") == "co"  # a suffix alone is kept


def test_currency():
    assert n.parse_currency("€") == "EUR"
    assert n.parse_currency("usd") == "USD"
    assert n.parse_currency("Amount due 29.573,74 €") == "EUR"
    assert n.parse_currency("dollars") is None


MONEY = FieldSpec(type="money", description="")
DATE = FieldSpec(type="date", description="")
NAME = FieldSpec(type="name", description="")
ID = FieldSpec(type="id", description="")
ENUM = FieldSpec(type="enum", description="", values=["cash", "card"])


def test_same_value_by_type():
    assert same_value(MONEY, 1234.5, "1.234,50 €", TOL)
    assert same_value(MONEY, 12.0, "-12.00", TOL)  # discounts compare as positive amounts
    assert not same_value(MONEY, 1234.5, "1234.52", TOL)
    assert same_value(DATE, "2026-03-04", "March 4, 2026", TOL)
    assert same_value(NAME, "Mossbank Systems LLC", "MOSSBANK SYSTEMS", TOL)
    assert same_value(ID, "INV-2026-0042", "inv-2026-0042 ", TOL)
    assert not same_value(ID, "INV-2026-0042", "PO-55120", TOL)
    assert same_value(ENUM, "card", "CARD", TOL)


def test_unparseable_predictions_raise():
    with pytest.raises(Unparseable):
        same_value(DATE, "2026-03-04", "04/03/2026", TOL)
    with pytest.raises(Unparseable):
        same_value(ENUM, "card", "cheque", TOL)


def test_value_in_text():
    assert value_in_text(MONEY, 2688.52, "VAT 10% 2.688,52 €", TOL)
    assert not value_in_text(MONEY, 2688.52, "VAT 10%", TOL)
    assert value_in_text(DATE, "2026-03-04", "Issued 04/03/2026", TOL)
    assert value_in_text(NAME, "Mossbank Systems LLC", "Invoice Mossbank Systems LLC", TOL)
    assert not value_in_text(NAME, "Mossbank Systems", "see above", TOL)


def test_numeric_date_order_and_safe_readings():
    import datetime as dt

    from doc_extraction_evals.normalize import date_reading_ok, numeric_date_order

    assert numeric_date_order("Issued 09/29/2026, due 11/13/2026") == "mdy"
    assert numeric_date_order("Date 29.09.2026") == "dmy"
    assert numeric_date_order("05/01/2026 only") is None
    assert numeric_date_order("13/01/2026 and 01/13/2026") is None  # mixed: unsettled
    may1, jan5 = dt.date(2026, 5, 1), dt.date(2026, 1, 5)
    assert date_reading_ok(may1, "Date 05/01/2026", None) is False  # two readings, no order
    assert date_reading_ok(may1, "Date 05/01/2026", "mdy") is True
    assert date_reading_ok(jan5, "Date 05/01/2026", "mdy") is False  # against the document
    assert date_reading_ok(may1, "2026-05-01", None) is None  # one reading only
    assert date_reading_ok(dt.date(2026, 9, 29), "09/29/2026", None) is None
    assert date_reading_ok(dt.date(2026, 3, 3), "03/03/2026", None) is None  # same both ways
